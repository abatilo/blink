use crate::tokenizer::{CALL_CLOSE, CALL_OPEN, FIRST_SPECIAL, Tokenizer};
use crate::tools::{Invocation, Tools};
use anyhow::{Result, bail, ensure};

const THINK_OPEN: u32 = 248068;
const THINK_CLOSE: u32 = 248069;

enum Mode {
    Text,
    Hidden,
    Function,
}

pub enum Delta {
    Text(String),
    Call(Invocation),
}

pub struct Output {
    mode: Mode,
    pending: Vec<u8>,
    pub calls: usize,
    pub hidden: usize,
}

impl Output {
    pub fn new() -> Self {
        Self {
            mode: Mode::Text,
            pending: Vec::new(),
            calls: 0,
            hidden: 0,
        }
    }

    pub fn push(&mut self, id: u32, tokenizer: &Tokenizer, tools: &Tools) -> Result<Option<Delta>> {
        if id < FIRST_SPECIAL {
            if matches!(self.mode, Mode::Hidden) {
                self.hidden += 1;
                return Ok(None);
            }
            return self.data(&tokenizer.bytes(&[id])?);
        }
        match (&self.mode, id) {
            (Mode::Text, THINK_OPEN) if self.pending.is_empty() && self.calls == 0 => {
                self.mode = Mode::Hidden
            }
            (Mode::Hidden, THINK_CLOSE) => self.mode = Mode::Text,
            (Mode::Text, CALL_OPEN) if self.pending.is_empty() && self.calls < 32 => {
                self.mode = Mode::Function
            }
            (Mode::Function, CALL_CLOSE) => {
                let call = tools.parse(std::str::from_utf8(&self.pending)?)?;
                self.pending.clear();
                self.mode = Mode::Text;
                self.calls += 1;
                return Ok(Some(Delta::Call(call)));
            }
            _ => bail!("unexpected output control token"),
        }
        Ok(None)
    }

    fn data(&mut self, bytes: &[u8]) -> Result<Option<Delta>> {
        self.pending.extend_from_slice(bytes);
        if matches!(self.mode, Mode::Function) {
            ensure!(self.pending.len() <= 65536, "tool body exceeds byte limit");
            return Ok(None);
        }
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(text) => text.len(),
            Err(error) if error.error_len().is_none() => error.valid_up_to(),
            Err(_) => bail!("invalid UTF-8 in output"),
        };
        if valid == 0 {
            return Ok(None);
        }
        let text = String::from_utf8(self.pending.drain(..valid).collect())?;
        if self.calls > 0 {
            ensure!(text.trim().is_empty(), "unexpected text after a tool call");
            return Ok(None);
        }
        Ok(Some(Delta::Text(text)))
    }

    pub fn finish(&self, stopped: bool) -> Result<&'static str> {
        ensure!(
            matches!(self.mode, Mode::Text) && self.pending.is_empty(),
            "truncated output"
        );
        if !stopped {
            return Ok("length");
        }
        Ok(if self.calls == 0 {
            "stop"
        } else {
            "tool_calls"
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn multibyte_text_is_emitted_only_at_codepoint_boundaries() {
        let mut output = Output::new();
        assert!(matches!(output.data(&[65,0xf0]).unwrap(),Some(Delta::Text(text)) if text=="A"));
        assert!(output.data(&[0x9f]).unwrap().is_none());
        assert!(output.finish(false).is_err());
        assert!(matches!(output.data(&[0x99,0x82]).unwrap(),Some(Delta::Text(text)) if text=="🙂"));
        assert_eq!(output.finish(true).unwrap(), "stop");
        assert!(output.data(&[0xff]).is_err());
    }

    #[test]
    fn reasoning_and_partial_calls_stay_private() {
        let tokenizer = Tokenizer::new().unwrap();
        let tools =
            Tools::compile(&[json!({"type":"function","function":{"name":"test"}})]).unwrap();
        let mut output = Output::new();
        for token in [THINK_OPEN, 0, 1, THINK_CLOSE, CALL_OPEN] {
            assert!(output.push(token, &tokenizer, &tools).unwrap().is_none());
        }
        assert_eq!(output.hidden, 2);
        assert!(
            output
                .data(b"\n<function=test>\n</function>\n")
                .unwrap()
                .is_none()
        );
        assert!(output.finish(false).is_err());
        assert!(matches!(
            output.push(CALL_CLOSE, &tokenizer, &tools).unwrap(),
            Some(Delta::Call(_))
        ));
        assert_eq!(output.finish(true).unwrap(), "tool_calls");
        assert_eq!(output.finish(false).unwrap(), "length");
    }
}
