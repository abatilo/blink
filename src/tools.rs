use anyhow::{Context, Result, bail, ensure};
use jsonschema::Validator;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

struct Definition {
    strings: HashSet<String>,
    validator: Validator,
}

#[derive(Default)]
pub struct Tools(HashMap<String, Definition>);

#[derive(Debug, PartialEq)]
pub struct Invocation {
    pub name: String,
    pub arguments: String,
}

fn name_valid(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn supported(schema: &Value) -> Result<()> {
    let fields = schema.as_object().context("expected a schema object")?;
    for (keyword, value) in fields {
        match keyword.as_str() {
            "properties" => {
                for (name, field) in value.as_object().context("invalid properties")? {
                    ensure!(name_valid(name), "unsupported property name");
                    supported(field)?;
                }
            }
            "items" => supported(value)?,
            "type" => ensure!(value.is_string(), "expected a single schema type"),
            "additionalProperties" => {
                ensure!(value.is_boolean(), "expected boolean additionalProperties")
            }
            "title" | "description" | "default" | "examples" | "enum" | "const" | "required"
            | "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf"
            | "minLength" | "maxLength" | "minItems" | "maxItems" | "uniqueItems"
            | "minProperties" | "maxProperties" => {}
            _ => bail!("unsupported schema keyword {keyword}"),
        }
    }
    Ok(())
}

impl Tools {
    pub fn compile(specification: &[Value]) -> Result<Self> {
        ensure!(specification.len() <= 128, "too many tools");
        let mut definitions = HashMap::new();
        for tool in specification {
            ensure!(tool["type"] == "function", "expected function tools");
            let function = &tool["function"];
            let name = function["name"].as_str().context("missing tool name")?;
            ensure!(name_valid(name), "invalid function name");
            let empty = json!({"type":"object","additionalProperties":false});
            let schema = function.get("parameters").unwrap_or(&empty);
            ensure!(
                schema["type"] == "object",
                "tool arguments must be an object"
            );
            supported(schema)?;
            let validator = jsonschema::validator_for(schema)
                .map_err(|_| anyhow::anyhow!("invalid schema for {name}"))?;
            let mut strings = HashSet::new();
            if let Some(properties) = schema["properties"].as_object() {
                for (key, property) in properties {
                    if property["type"] == "string" {
                        strings.insert(key.clone());
                    }
                }
            }
            let definition = Definition { strings, validator };
            ensure!(
                definitions.insert(name.to_owned(), definition).is_none(),
                "duplicate tool name"
            );
        }
        Ok(Self(definitions))
    }

    pub fn parse(&self, body: &str) -> Result<Invocation> {
        let normalized = body.replace("\r\n", "\n");
        let (name, mut rest) = normalized
            .trim()
            .strip_prefix("<function=")
            .and_then(|s| s.split_once(">\n"))
            .context("invalid tool call")?;
        let definition = self.0.get(name).context("unknown tool")?;
        let mut arguments = Map::new();
        while let Some(parameter) = rest.strip_prefix("<parameter=") {
            let (key, tail) = parameter
                .split_once(">\n")
                .context("invalid parameter name")?;
            ensure!(name_valid(key), "unsupported parameter name");
            let (text, tail) = tail
                .split_once("\n</parameter>\n")
                .context("incomplete tool parameter")?;
            let value = if definition.strings.contains(key) {
                Value::String(text.to_owned())
            } else {
                match serde_json::from_str(text) {
                    Ok(value) => value,
                    Err(_) => Value::String(text.to_owned()),
                }
            };
            ensure!(
                arguments.insert(key.to_owned(), value).is_none(),
                "duplicate tool parameter"
            );
            rest = tail;
        }
        ensure!(rest == "</function>", "unexpected tool body");
        let arguments = Value::Object(arguments);
        ensure!(
            definition.validator.is_valid(&arguments),
            "tool arguments do not match schema"
        );
        Ok(Invocation {
            name: name.to_owned(),
            arguments: arguments.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn postal_code(kind: &str) -> Value {
        json!({"type":"function","function":{"name":"find","parameters":{"type":"object","properties":{"code":{"type":kind}},"required":["code"],"additionalProperties":false}}})
    }

    #[test]
    fn schema_preserves_string_and_integer_types() {
        for (kind, value) in [("string", json!("75001")), ("integer", json!(75001))] {
            let tools = Tools::compile(&[postal_code(kind)]).unwrap();
            let call = tools
                .parse("\n<function=find>\n<parameter=code>\n75001\n</parameter>\n</function>\n")
                .unwrap();
            assert_eq!(call.arguments, json!({"code":value}).to_string());
        }
    }

    #[test]
    fn malformed_calls_cannot_be_dispatched() {
        let tools = Tools::compile(&[postal_code("integer")]).unwrap();
        for body in [
            "<function=other>\n</function>",
            "<function=find>\n</function>",
            "<function=find>\n<parameter=code>\nfalse\n</parameter>\n</function>",
            "<function=find>\n<parameter=code>\n1\n</parameter>",
            "<function=find>\n<parameter=code>\n1\n</parameter>\n<parameter=code>\n2\n</parameter>\n</function>",
        ] {
            assert!(tools.parse(body).is_err());
        }
    }

    #[test]
    fn reject_unsupported_schemas_before_generation() {
        let mut tool = postal_code("string");
        tool["function"]["parameters"]["$ref"] = json!("file:///etc/hosts");
        assert!(Tools::compile(&[tool]).is_err());
    }
}
