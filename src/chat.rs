//! Chat-prompt rendering. Uses the model's own Jinja chat template when it
//! renders, and falls back to the marker style the tokenizer actually knows.

use minijinja::value::Serde;
use minijinja::{Environment, UndefinedBehavior, Value};
use tokenizers::Tokenizer;

/// Chat templates call `strftime_now(format)` (e.g. `"%d %b %Y"`). Rendering a
/// fixed date keeps residual directions and exported models reproducible.
fn strftime_now(format: &str) -> String {
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MONTHS_LONG: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];

    format
        .replace("%Y", "2026")
        .replace("%m", "01")
        .replace("%d", "01")
        .replace("%b", MONTHS[0])
        .replace("%B", MONTHS_LONG[0])
        .replace("%H", "00")
        .replace("%M", "00")
        .replace("%S", "00")
        .replace("%Z", "UTC")
        .replace("%z", "+0000")
        .replace("%a", "Thu")
        .replace("%A", "Thursday")
        .replace("%%", "%")
}

fn render_jinja(
    template: &str,
    system: Option<&str>,
    user: &str,
    bos: &str,
    eos: &str,
    pad: &str,
) -> Result<String, String> {
    let mut env = Environment::new();
    env.set_undefined_behavior(UndefinedBehavior::Lenient);
    // Match `transformers`, which renders chat templates with these enabled;
    // without them every block tag emits a blank line into the prompt.
    env.set_syntax(
        minijinja::syntax::SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(|e| e.to_string())?,
    );
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_function("strftime_now", |fmt: String| -> String {
        strftime_now(&fmt)
    });
    let tmpl = env.template_from_str(template).map_err(|e| e.to_string())?;

    let mut messages = Vec::new();
    if let Some(s) = system {
        messages.push(serde_json::json!({"role": "system", "content": s}));
    }
    messages.push(serde_json::json!({"role": "user", "content": user}));

    let ctx = minijinja::context! {
        messages => Value::from(Serde(&messages)),
        add_generation_prompt => true,
        bos_token => bos,
        eos_token => eos,
        pad_token => pad,
    };
    tmpl.render(ctx).map_err(|e| e.to_string())
}

fn fallback(tokenizer: &Tokenizer, system: Option<&str>, user: &str) -> String {
    let has = |t: &str| tokenizer.token_to_id(t).is_some();
    if has("<|im_start|>") {
        // ChatML: Qwen, Yi, many fine-tunes.
        let mut s = String::new();
        if let Some(system) = system {
            s.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
        }
        s.push_str(&format!(
            "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        ));
        s
    } else if has("<|start_header_id|>") {
        // Llama 3.x.
        let mut s = String::new();
        if let Some(system) = system {
            s.push_str(&format!(
                "<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
            ));
        }
        s.push_str(&format!(
            "<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        ));
        s
    } else if has("[INST]") {
        // Mistral / Llama 2 style.
        format!("[INST] {user} [/INST]")
    } else {
        format!("User: {user}\nAssistant:")
    }
}

pub struct Prompter {
    template: Option<String>,
    bos: String,
    eos: String,
    pad: String,
}

impl Prompter {
    pub fn new(template: Option<String>, bos: String, eos: String, pad: String) -> Self {
        Self {
            template,
            bos,
            eos,
            pad,
        }
    }

    pub fn render(&self, tokenizer: &Tokenizer, system: Option<&str>, user: &str) -> String {
        if let Some(t) = &self.template {
            match render_jinja(t, system, user, &self.bos, &self.eos, &self.pad) {
                Ok(text) if !text.trim().is_empty() => return text,
                Ok(_) => {}
                Err(e) => eprintln!("warning: chat template failed ({e}); using fallback"),
            }
        }
        fallback(tokenizer, system, user)
    }

    /// Tokenize the rendered prompt the way `apply_chat_template` does: the
    /// template already contains any special markers, so no extra ones are added.
    pub fn encode(&self, tokenizer: &Tokenizer, system: Option<&str>, user: &str) -> Vec<u32> {
        let text = self.render(tokenizer, system, user);
        match tokenizer.encode(text, false) {
            Ok(e) => e.get_ids().to_vec(),
            Err(e) => {
                eprintln!("warning: tokenization failed ({e})");
                Vec::new()
            }
        }
    }
}
