use crate::engine::{self, Engine};
use crate::output::{Delta, Output};
use crate::tokenizer::{Chat, Message, Tokenizer};
use crate::tools::{Invocation, Tools};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::Sender;

pub const MODEL: &str = "blink";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    model: String,
    messages: Vec<Message>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<String>,
    stream: bool,
    stream_options: Option<StreamOptions>,
    #[serde(alias = "max_tokens")]
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    prompt_cache_key: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}

pub struct Prepared {
    tokens: Vec<u32>,
    limit: usize,
    tools: Tools,
    usage: bool,
    key: Option<String>,
}

impl Request {
    pub fn prepare(self, tokenizer: &Tokenizer, capacity: usize) -> Result<Prepared> {
        ensure!(self.model == MODEL, "model must be blink");
        ensure!(self.stream, "stream must be true");
        ensure!(
            self.temperature.unwrap_or(0.) == 0.,
            "only greedy decoding is supported"
        );
        let limit = self.max_completion_tokens.unwrap_or(512);
        ensure!((1..capacity).contains(&limit), "invalid completion budget");
        if let Some(key) = &self.prompt_cache_key {
            ensure!(
                !key.is_empty() && key.len() <= 128,
                "invalid prompt_cache_key"
            );
        }
        let tools = Tools::compile(self.tools.as_deref().unwrap_or_default())?;
        let (specifications, tools) = match self.tool_choice.as_deref() {
            Some("none") => (None, Tools::default()),
            None | Some("auto") => (self.tools, tools),
            _ => anyhow::bail!("unsupported tool_choice"),
        };
        let chat = Chat {
            messages: self.messages,
            tools: specifications,
        };
        let tokens = tokenizer.encode(&chat)?;
        ensure!(
            tokens.len() <= capacity - limit,
            "prompt and completion exceed context window"
        );
        Ok(Prepared {
            tokens,
            limit,
            tools,
            key: self.prompt_cache_key,
            usage: self
                .stream_options
                .is_some_and(|options| options.include_usage),
        })
    }
}

pub struct Prefix {
    key: String,
    tokens: Vec<u32>,
}

fn reusable(previous: Option<&Prefix>, key: Option<&str>, prompt: &[u32]) -> usize {
    if let Some(previous) = previous
        && Some(previous.key.as_str()) == key
        && prompt.len() > previous.tokens.len()
        && prompt.starts_with(&previous.tokens)
    {
        return previous.tokens.len();
    }
    0
}

#[derive(Debug)]
pub struct DeviceFault;
impl fmt::Display for DeviceFault {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("device execution failed")
    }
}

pub struct Stream {
    sender: Sender<String>,
    created: u64,
    id: String,
    started: Instant,
}

impl Stream {
    pub fn new(sender: Sender<String>) -> Result<Self> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
        Ok(Self {
            sender,
            created: now.as_secs(),
            id: format!("chatcmpl-{:x}", now.as_nanos()),
            started: Instant::now(),
        })
    }

    fn active(&self) -> Result<()> {
        ensure!(!self.sender.is_closed(), "disconnected");
        ensure!(
            self.started.elapsed() < Duration::from_secs(7200),
            "generation expired"
        );
        Ok(())
    }

    fn send(&self, data: String) -> Result<()> {
        self.active()?;
        tokio::runtime::Handle::current()
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(15), self.sender.send(data)).await
            })
            .context("client stalled")?
            .map_err(|_| anyhow::anyhow!("disconnected"))
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Result<()> {
        self.send(json!({"id":self.id,"object":"chat.completion.chunk","created":self.created,"model":MODEL,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]}).to_string())
    }

    fn call(&self, index: usize, call: Invocation) -> Result<()> {
        let id = format!("call_{}_{index}", self.id);
        self.chunk(json!({"tool_calls":[{"index":index,"id":id,"type":"function","function":{"name":call.name,"arguments":""}}]}),None)?;
        let mut arguments = call.arguments.as_str();
        while !arguments.is_empty() {
            let end = arguments.floor_char_boundary(64);
            self.chunk(
                json!({"tool_calls":[{"index":index,"function":{"arguments":&arguments[..end]}}]}),
                None,
            )?;
            arguments = &arguments[end..];
        }
        Ok(())
    }

    pub fn fail(&self, message: &str) {
        let error =
            json!({"error":{"message":message,"type":"server_error","code":"generation_failed"}});
        if self.send(error.to_string()).is_ok() {
            let _ = self.send("[DONE]".into());
        }
    }
}

pub struct Session {
    tokenizer: Tokenizer,
    engine: Engine,
    previous: Option<Prefix>,
}

impl Session {
    pub fn new(mut engine: Engine, tokenizer: Tokenizer) -> Result<Self> {
        engine.append(&[248045], 1)?;
        engine.reset()?;
        Ok(Self {
            engine,
            tokenizer,
            previous: None,
        })
    }

    pub fn prepare(&self, request: Request) -> Result<Prepared> {
        request.prepare(&self.tokenizer, self.engine.capacity())
    }

    pub fn generate(&mut self, request: Prepared, stream: &Stream) -> Result<()> {
        let cached = reusable(
            self.previous.take().as_ref(),
            request.key.as_deref(),
            &request.tokens,
        );
        stream.chunk(json!({"role":"assistant"}), None)?;
        if cached == 0 {
            self.engine.reset().context(DeviceFault)?;
        }
        let mut tokens = request.tokens;
        let prompt = tokens.len();
        let mut remaining = &tokens[cached..];
        let chunk = self.engine.chunk();
        while remaining.len() > chunk {
            stream.active()?;
            self.engine
                .prefill_chunk(&remaining[..chunk])
                .context(DeviceFault)?;
            remaining = &remaining[chunk..];
        }
        stream.active()?;
        let mut id = self.engine.append(remaining, chunk).context(DeviceFault)?;
        let prefill = stream.started.elapsed().as_secs_f64();
        let mut output = Output::new();
        let mut generated = 0;
        let mut stopped = false;
        let mut first = None;
        let mut visible = None;
        for step in 0..request.limit {
            stream.active()?;
            generated += 1;
            if engine::stop(id) {
                stopped = true;
                break;
            }
            if let Some(delta) = output.push(id, &self.tokenizer, &request.tools)? {
                match delta {
                    Delta::Text(text) => {
                        stream.chunk(json!({"content":text}), None)?;
                        if visible.is_none() && !text.trim().is_empty() {
                            visible = Some(crate::PROCESS_START.elapsed().as_secs_f64());
                        }
                    }
                    Delta::Call(call) => stream.call(output.calls - 1, call)?,
                }
                first.get_or_insert_with(|| stream.started.elapsed().as_secs_f64());
            }
            if step + 1 < request.limit {
                tokens.push(id);
                id = self.engine.append(&[id], 1).context(DeviceFault)?;
            }
        }
        let finish = output.finish(stopped)?;
        stream.chunk(json!({}), Some(finish))?;
        let useful = match finish {
            "tool_calls" => Some(crate::PROCESS_START.elapsed().as_secs_f64()),
            "stop" => visible,
            _ => None,
        };
        if request.usage {
            stream.send(json!({"id":stream.id,"object":"chat.completion.chunk","created":stream.created,"model":MODEL,"choices":[],"usage":{
                "prompt_tokens":prompt,"completion_tokens":generated,"total_tokens":prompt+generated,
                "prompt_tokens_details":{"cached_tokens":cached},"completion_tokens_details":{"reasoning_tokens":output.hidden}
            }}).to_string())?;
        }
        stream.send("[DONE]".into())?;
        if stopped && let Some(key) = request.key {
            self.previous = Some(Prefix { key, tokens });
        }
        let prompt_at = stream
            .started
            .duration_since(*crate::PROCESS_START)
            .as_secs_f64();
        eprintln!(
            "prompt={prompt} cached={cached} generated={generated} hidden={} prefill={prefill:.4} first={first:?} total={:.4} finish={finish} prompt_at={prompt_at:.6} useful_at={useful:?}",
            output.hidden,
            stream.started.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_requires_a_key_and_an_exact_extension() {
        let prefix = Prefix {
            key: "first".into(),
            tokens: vec![3, 1, 2],
        };
        for (key, ids, expected) in [
            (None, vec![3, 1, 2, 7], 0),
            (Some("second"), vec![3, 1, 2, 7], 0),
            (Some("first"), vec![3, 1, 2], 0),
            (Some("first"), vec![3, 2, 1, 7], 0),
            (Some("first"), vec![3, 1, 2, 7], 3),
        ] {
            assert_eq!(reusable(Some(&prefix), key, &ids), expected);
        }
    }

    #[test]
    fn streamed_calls_keep_unique_ids_and_complete_utf8_arguments() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (sender, mut receiver) = tokio::sync::mpsc::channel(12);
        let expected = [
            json!({"path":"🪻".repeat(40)}).to_string(),
            json!({"path":r#"a "quoted" filename\with\slashes"#}).to_string(),
        ];
        let arguments = expected.clone();
        runtime.block_on(async move {
            tokio::task::spawn_blocking(move || {
                let stream = Stream::new(sender).unwrap();
                for (index, arguments) in arguments.into_iter().enumerate() {
                    let call = Invocation {
                        name: "read_file".into(),
                        arguments,
                    };
                    stream.call(index, call).unwrap();
                }
                stream.chunk(json!({}), Some("tool_calls")).unwrap();
                stream.send("[DONE]".into()).unwrap();
            })
            .await
            .unwrap();
        });
        let mut identifiers = std::collections::HashSet::new();
        for (index, arguments) in expected.iter().enumerate() {
            let mut data = String::new();
            let mut parts = 0;
            while data.len() < arguments.len() {
                let chunk: Value = serde_json::from_str(&receiver.try_recv().unwrap()).unwrap();
                let call = &chunk["choices"][0]["delta"]["tool_calls"][0];
                assert_eq!(call["index"], index);
                if parts == 0 {
                    assert!(identifiers.insert(call["id"].as_str().unwrap().to_owned()));
                    assert_eq!(call["function"]["name"], "read_file");
                } else {
                    assert!(call.get("id").is_none());
                    assert!(call["function"].get("name").is_none());
                }
                let part = call["function"]["arguments"].as_str().unwrap();
                assert!(part.len() <= 64);
                data.push_str(part);
                parts += 1;
            }
            assert_eq!(data, *arguments);
        }
        let finish: Value = serde_json::from_str(&receiver.try_recv().unwrap()).unwrap();
        assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(receiver.try_recv().unwrap(), "[DONE]");
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn prompt_and_budget_share_one_window() {
        let tokenizer = Tokenizer::new().unwrap();
        let sample: Value =
            serde_json::from_str(include_str!("../model/chat.jsonl").lines().next().unwrap())
                .unwrap();
        for (budget, valid) in [(0, false), (91, true), (92, false)] {
            let request:Request=serde_json::from_value(json!({"model":MODEL,"messages":sample["messages"],"stream":true,"max_completion_tokens":budget})).unwrap();
            assert_eq!(request.prepare(&tokenizer, 128).is_ok(), valid);
        }
    }
}
