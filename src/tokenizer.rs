use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashSet;
use std::fmt::Write;
use std::io::{self, BufRead};
use tiktoken_rs::CoreBPE;

pub const FIRST_SPECIAL: u32 = 248044;
pub const CALL_OPEN: u32 = 248058;
pub const CALL_CLOSE: u32 = 248059;
const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Part {
    Text { text: String },
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
pub struct Function {
    pub name: String,
    pub arguments: String,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Call {
    Function { id: String, function: Function },
}

#[derive(Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    #[serde(alias = "developer")]
    System {
        content: Content,
    },
    User {
        content: Content,
    },
    Assistant {
        content: Option<Content>,
        tool_calls: Option<Vec<Call>>,
    },
    Tool {
        content: Content,
        tool_call_id: String,
    },
}

#[derive(Deserialize)]
pub struct Chat {
    pub messages: Vec<Message>,
    pub tools: Option<Vec<Value>>,
}

pub struct Tokenizer(CoreBPE);

impl Tokenizer {
    pub fn new() -> Result<Self> {
        let mut bytes = &include_bytes!("../model/vocabulary.bin")[..];
        let mut tokens = Vec::with_capacity(crate::engine::VOCABULARY);
        while let Some((&length, rest)) = bytes.split_first() {
            let (token, remaining) = rest
                .split_at_checked(length as usize)
                .context("invalid token length")?;
            tokens.push(token);
            bytes = remaining;
        }
        ensure!(
            tokens.len() == crate::engine::VOCABULARY,
            "unexpected vocabulary size"
        );
        let (ordinary, special) = tokens.split_at(FIRST_SPECIAL as usize);
        let ranks = ordinary
            .iter()
            .enumerate()
            .map(|(id, token)| (token.to_vec(), id as u32))
            .collect();
        let special = special
            .iter()
            .enumerate()
            .map(|(id, token)| {
                Ok((
                    std::str::from_utf8(token)?.to_owned(),
                    id as u32 + FIRST_SPECIAL,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self(CoreBPE::new(ranks, special, SPLIT)?))
    }

    pub fn bytes(&self, tokens: &[u32]) -> Result<Vec<u8>> {
        Ok(self.0.decode_bytes(tokens)?)
    }

    pub fn encode(&self, chat: &Chat) -> Result<Vec<u32>> {
        ensure!(!chat.messages.is_empty(), "messages cannot be empty");
        let mut prompt = Prompt {
            bpe: &self.0,
            tokens: Vec::new(),
        };
        prompt.control("<|im_start|>system\n");
        prompt.text("Reasoning effort is set to off.");
        if let Some(tools) = &chat.tools
            && !tools.is_empty()
        {
            prompt.tools(tools);
        }
        prompt.control("<|im_end|>\n");
        let mut identifiers = HashSet::new();
        let mut cursor = 0;
        while let Some(message) = chat.messages.get(cursor) {
            cursor += 1;
            match message {
                Message::System { content } => {
                    prompt.control("<|im_start|>system\n");
                    prompt.content(content, false);
                    prompt.control("<|im_end|>\n");
                }
                Message::User { content } => {
                    prompt.control("<|im_start|>user\n");
                    prompt.content(content, false);
                    prompt.control("<|im_end|>\n");
                }
                Message::Assistant {
                    content,
                    tool_calls,
                } => {
                    prompt.control("<|im_start|>assistant\n<think></think>");
                    if let Some(content) = content {
                        prompt.content(content, true);
                    }
                    let calls = tool_calls.as_deref().unwrap_or_default();
                    for Call::Function { id, function } in calls {
                        ensure!(
                            !id.is_empty() && identifiers.insert(id),
                            "tool call IDs must be unique"
                        );
                        prompt.call(function)?;
                    }
                    prompt.control("<|im_end|>\n");
                    let replies = chat
                        .messages
                        .get(cursor..cursor + calls.len())
                        .context("missing tool result")?;
                    for Call::Function { id, .. } in calls {
                        let content = replies
                            .iter()
                            .find_map(|reply| match reply {
                                Message::Tool {
                                    tool_call_id,
                                    content,
                                } if tool_call_id == id => Some(content),
                                _ => None,
                            })
                            .context("unmatched tool result")?;
                        prompt.control("<|im_start|>tool\n");
                        prompt.content(content, false);
                        prompt.control("\n<|im_end|>\n");
                    }
                    cursor += calls.len();
                }
                Message::Tool { .. } => anyhow::bail!("unexpected tool result"),
            }
        }
        prompt.control("<|im_start|>assistant\n<think></think>");
        Ok(prompt.tokens)
    }
}

fn render(value: &Value) -> String {
    match value {
        Value::Array(values) => format!(
            "[{}]",
            values.iter().map(render).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(key, value)| format!("{}: {}", Value::String(key.clone()), render(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => value.to_string(),
    }
}

struct Prompt<'a> {
    bpe: &'a CoreBPE,
    tokens: Vec<u32>,
}

impl Prompt<'_> {
    fn text(&mut self, value: &str) {
        self.tokens.extend(self.bpe.encode_ordinary(value));
    }

    fn control(&mut self, value: &str) {
        self.tokens
            .extend(self.bpe.encode_with_special_tokens(value));
    }

    fn content(&mut self, content: &Content, trim: bool) {
        match content {
            Content::Text(text) => self.text(if trim { text.trim() } else { text }),
            Content::Parts(parts) => {
                for (index, Part::Text { text }) in parts.iter().enumerate() {
                    let mut text = text.as_str();
                    if trim && index == 0 {
                        text = text.trim_start();
                    }
                    if trim && index + 1 == parts.len() {
                        text = text.trim_end();
                    }
                    self.text(text);
                }
            }
        }
    }

    fn call(&mut self, function: &Function) -> Result<()> {
        self.tokens.push(CALL_OPEN);
        self.control("\n");
        let mut body = format!("<function={}>\n", function.name);
        let arguments: Value =
            serde_json::from_str(&function.arguments).context("malformed tool arguments")?;
        for (name, value) in arguments
            .as_object()
            .context("tool arguments must be an object")?
        {
            let text = match value {
                Value::String(text) => text.clone(),
                _ => render(value),
            };
            writeln!(body, "<parameter={name}>\n{text}\n</parameter>")?;
        }
        body.push_str("</function>\n");
        self.text(&body);
        self.tokens.push(CALL_CLOSE);
        Ok(())
    }

    fn tools(&mut self, tools: &[Value]) {
        self.control("\n\n");
        self.control("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for tool in tools {
            self.text(&render(tool));
            self.control("\n");
        }
        self.control("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.control("<tool_call>\n");
        self.text("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        self.tokens.push(CALL_CLOSE);
    }
}

pub fn encode_input() -> Result<()> {
    let tokenizer = Tokenizer::new()?;
    for line in io::stdin().lock().lines() {
        let chat = serde_json::from_str(&line?)?;
        let ids = tokenizer.encode(&chat)?;
        let text = String::from_utf8(tokenizer.bytes(&ids)?)?;
        println!("{}", serde_json::json!({"ids":ids,"text":text}));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_results_must_match_and_follow_their_calls() {
        let tokenizer = Tokenizer::new().unwrap();
        let fixture = include_str!("../model/chat.jsonl").lines().last().unwrap();
        let mut conversation: Value = serde_json::from_str(fixture).unwrap();
        conversation["messages"][2]["tool_call_id"] = "unknown".into();
        let chat = serde_json::from_value(conversation).unwrap();
        assert!(tokenizer.encode(&chat).is_err());
    }

    #[test]
    fn simultaneous_results_follow_call_order_and_cannot_repeat() {
        let tokenizer = Tokenizer::new().unwrap();
        let mut messages = vec![
            serde_json::json!({"role":"user", "content":"Read both files."}),
            serde_json::json!({"role":"assistant", "tool_calls":[
                {"id":"one","type":"function","function":{"name":"read_file","arguments":r#"{"path":"a"}"#}},
                {"id":"two","type":"function","function":{"name":"read_file","arguments":r#"{"path":"b"}"#}}
            ]}),
            serde_json::json!({"role":"tool","tool_call_id":"one","content":"first answer"}),
            serde_json::json!({"role":"tool","tool_call_id":"two","content":"second answer"}),
        ];
        let encode = |messages: &[Value]| {
            let chat: Chat =
                serde_json::from_value(serde_json::json!({"messages": messages})).unwrap();
            tokenizer.encode(&chat)
        };
        let ordered = encode(&messages).unwrap();
        let text = String::from_utf8(tokenizer.bytes(&ordered).unwrap()).unwrap();
        assert!(text.find("first answer").unwrap() < text.find("second answer").unwrap());
        messages.swap(2, 3);
        assert_eq!(ordered, encode(&messages).unwrap());
        messages[2] = messages[3].clone();
        assert!(encode(&messages).is_err());
        messages.pop();
        assert!(encode(&messages).is_err());
    }

    #[test]
    fn tool_ids_must_be_unique_across_assistant_turns() {
        let tokenizer = Tokenizer::new().unwrap();
        let fixture = include_str!("../model/chat.jsonl").lines().last().unwrap();
        let mut conversation: Value = serde_json::from_str(fixture).unwrap();
        let messages = conversation["messages"].as_array_mut().unwrap();
        messages.extend_from_within(..);
        let chat = serde_json::from_value(conversation).unwrap();
        assert!(tokenizer.encode(&chat).is_err());
    }

    #[test]
    fn text_and_tools_match_pinned_reference_ids() {
        let tokenizer = Tokenizer::new().unwrap();
        for (case, line) in include_str!("../model/chat.jsonl").lines().enumerate() {
            let chat: Chat = serde_json::from_str(line).unwrap();
            let expected: Value = serde_json::from_str(line).unwrap();
            assert_eq!(
                tokenizer.encode(&chat).unwrap(),
                serde_json::from_value::<Vec<u32>>(expected["ids"].clone()).unwrap(),
                "case {case}"
            );
        }
    }
}
