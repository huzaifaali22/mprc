// Renders a serde_json::Value the way Python would repr() a dict, so CLI
// output visually matches the original scripts' `print(dict)` calls.

pub fn python_dict_repr(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("'{}': {}", k, python_value_repr(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        other => python_value_repr(other),
    }
}

fn python_value_repr(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => format!("'{}'", s),
        serde_json::Value::Null => "None".to_string(),
        serde_json::Value::Bool(b) => if *b { "True".to_string() } else { "False".to_string() },
        other => other.to_string(),
    }
}
