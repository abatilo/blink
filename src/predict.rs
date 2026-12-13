use crate::engine::{self, Configuration, Engine};
use crate::output::{Delta, Output};
use crate::tokenizer::Tokenizer;
use crate::tools::Tools;
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead};
use std::time::Instant;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    ids: Vec<u32>,
    max_tokens: usize,
    chunk: Option<usize>,
    #[serde(default)]
    profile: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Completion {
    ids: Vec<u32>,
    #[serde(default)]
    tools: Vec<Value>,
}

fn decoded(tokenizer: &Tokenizer, completion: Completion) -> Result<Value> {
    let tools = Tools::compile(&completion.tools)?;
    let mut output = Output::new();
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut stopped = false;
    ensure!(!completion.ids.is_empty(), "empty completion");
    for id in completion.ids {
        ensure!(!stopped, "tokens after the end of the completion");
        if engine::stop(id) {
            stopped = true;
            continue;
        }
        match output.push(id, tokenizer, &tools)? {
            None => {}
            Some(Delta::Text(delta)) => text.push_str(&delta),
            Some(Delta::Call(call)) => {
                calls.push(json!({"name":call.name,"arguments":call.arguments}))
            }
        }
    }
    let finish = output.finish(stopped)?;
    if finish != "tool_calls" {
        calls.clear();
    }
    Ok(json!({"text":text,"finish_reason":finish,"calls":calls,"reasoning_tokens":output.hidden}))
}

pub fn decode() -> Result<()> {
    let tokenizer = Tokenizer::new()?;
    for line in io::stdin().lock().lines() {
        let completion = serde_json::from_str(&line?)?;
        let result = match decoded(&tokenizer, completion) {
            Ok(output) => output,
            Err(error) => json!({"error":error.to_string()}),
        };
        println!("{result}");
    }
    Ok(())
}

pub fn score(options: &[String]) -> Result<()> {
    let mut engine = Engine::new(Configuration::parse(options)?)?;
    for line in io::stdin().lock().lines() {
        let tokens: Vec<u32> = serde_json::from_str(&line?)?;
        engine.reset()?;
        println!("{}", serde_json::to_string(&engine.teacher(&tokens)?)?);
    }
    Ok(())
}

pub fn run(options: &[String]) -> Result<()> {
    let mut engine = Engine::new(Configuration::parse(options)?)?;
    for line in io::stdin().lock().lines() {
        let prompt: Prompt = serde_json::from_str(&line?)?;
        ensure!(
            prompt.max_tokens > 0
                && prompt.max_tokens <= engine.capacity()
                && prompt.ids.len() <= engine.capacity() - prompt.max_tokens,
            "invalid token budget"
        );
        engine.profile = prompt.profile.then(engine::Profile::default);
        let start = Instant::now();
        engine.reset()?;
        let mut next = engine.append(&prompt.ids, prompt.chunk.unwrap_or(engine.chunk()))?;
        let prefill = start.elapsed().as_secs_f64();
        let prefill_ms = engine
            .profile
            .as_mut()
            .map(|profile| std::mem::take(&mut profile.milliseconds));
        let mut ids = Vec::new();
        let mut first = Vec::new();
        for step in 0..prompt.max_tokens {
            ids.push(next);
            if step == 0 {
                let mut scores = engine.scores()?;
                ensure!(next == engine::greedy(&scores), "GPU selection mismatch");
                for _ in 0..8 {
                    let id = engine::greedy(&scores) as usize;
                    first.push((id, scores[id]));
                    scores[id] = f32::NEG_INFINITY;
                }
            }
            if engine::stop(next) || step + 1 == prompt.max_tokens {
                break;
            }
            next = engine.append(&[next], 1)?;
        }
        let elapsed = start.elapsed().as_secs_f64();
        if let Some(profile) = engine.profile.take() {
            eprintln!(
                "{}",
                json!({"prefill_ms":prefill_ms, "decode_ms":profile.milliseconds})
            );
        }
        println!(
            "{}",
            json!({"prompt":prompt.ids.len(),"prefill":prefill,"elapsed":elapsed,"ids":ids,"top":first})
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complete_tool_turns_are_eligible_for_scoring() {
        let tokenizer = Tokenizer::new().unwrap();
        let fixture: Value = include_str!("../model/chat.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .find(|row| {
                row["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|message| message["role"] == "tool")
            })
            .unwrap();
        let tokens: Vec<u32> = serde_json::from_value(fixture["ids"].clone()).unwrap();
        let start = tokens
            .iter()
            .rposition(|id| *id == crate::tokenizer::CALL_OPEN)
            .unwrap();
        let end = tokens
            .iter()
            .rposition(|id| *id == crate::tokenizer::CALL_CLOSE)
            .unwrap();
        let call = &tokens[start..=end];
        let decode = |ids| {
            decoded(
                &tokenizer,
                Completion {
                    ids,
                    tools: fixture["tools"].as_array().unwrap().clone(),
                },
            )
        };
        assert!(decode(call[..call.len() - 1].to_vec()).is_err());
        assert_eq!(decode(call.to_vec()).unwrap()["calls"], json!([]));
        let result = decode([call, call, &[248046]].concat()).unwrap();
        assert_eq!(result["finish_reason"], "tool_calls");
        assert_eq!(result["calls"].as_array().unwrap().len(), 2);
        assert_eq!(result["calls"][0]["name"], "read_file");
    }

    #[test]
    fn offline_scoring_obeys_stop_tokens_and_keeps_reasoning_private() {
        let tokenizer = Tokenizer::new().unwrap();
        let decode = |ids| {
            decoded(
                &tokenizer,
                Completion {
                    ids,
                    tools: Vec::new(),
                },
            )
        };
        let completed = decode(vec![248068, 0, 1, 248069, 19, 248046]).unwrap();
        assert_eq!(completed["text"], "4");
        assert_eq!(completed["finish_reason"], "stop");
        assert_eq!(completed["reasoning_tokens"], 2);
        assert_eq!(decode(vec![19]).unwrap()["finish_reason"], "length");
        assert!(decode(vec![248046, 19]).is_err());
        assert!(decode(vec![248058, 19, 248046]).is_err());
        assert!(decode(vec![248320]).is_err());
        assert!(decode(vec![]).is_err());
    }
}
