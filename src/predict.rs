use crate::engine::{self, CHUNK, Engine, WINDOW};
use crate::plan::Settings;
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;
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

pub fn score(options: &[String]) -> Result<()> {
    let mut engine = Engine::new(Settings::parse(options)?, WINDOW)?;
    for line in io::stdin().lock().lines() {
        let tokens: Vec<u32> = serde_json::from_str(&line?)?;
        engine.reset()?;
        println!("{}", serde_json::to_string(&engine.teacher(&tokens)?)?);
    }
    Ok(())
}

pub fn run(options: &[String]) -> Result<()> {
    let mut engine = Engine::new(Settings::parse(options)?, WINDOW)?;
    for line in io::stdin().lock().lines() {
        let prompt: Prompt = serde_json::from_str(&line?)?;
        ensure!(
            prompt.max_tokens > 0
                && prompt.max_tokens <= WINDOW
                && prompt.ids.len() <= WINDOW - prompt.max_tokens,
            "invalid token budget"
        );
        engine.profile = prompt.profile.then(engine::Profile::default);
        let start = Instant::now();
        engine.reset()?;
        let mut next = engine.append(&prompt.ids, prompt.chunk.unwrap_or(CHUNK))?;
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
