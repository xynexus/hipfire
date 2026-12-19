use clap::{Args, Subcommand};
use hipfire_config::HipfireConfig;
use hipfire_model::model_display_name;
use serde_json::{json, Value};

use crate::model::find_model;

#[derive(Debug, Args)]
pub struct AdminArgs {
    /// Override admin API host. Defaults to config host, with 0.0.0.0 mapped to 127.0.0.1.
    #[arg(long, global = true)]
    pub host: Option<String>,
    /// Override admin API port. Defaults to config port.
    #[arg(long, global = true)]
    pub port: Option<u16>,
    #[command(subcommand)]
    pub command: AdminCommand,
}

#[derive(Debug, Subcommand)]
pub enum AdminCommand {
    /// Combined status snapshot for scripts and agents
    Status,
    /// Send one non-streaming chat request through /v1/chat/completions
    Chat {
        /// Model name, shorthand, alias, or path. Defaults to server config when omitted.
        #[arg(long)]
        model: Option<String>,
        /// Optional system message
        #[arg(long)]
        system: Option<String>,
        /// Max tokens to generate
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Sampling temperature
        #[arg(long)]
        temperature: Option<f64>,
        /// Nucleus sampling top-p
        #[arg(long)]
        top_p: Option<f64>,
        /// Print only the assistant message text
        #[arg(long)]
        text: bool,
        /// User prompt text
        #[arg(required = true, trailing_var_arg = true)]
        prompt: Vec<String>,
    },
    /// Raw /health payload
    Health,
    /// Local model registry from the admin API
    Models,
    /// Resolved runtime config
    Config {
        /// Resolve config for a specific model name, shorthand, alias, or path
        #[arg(long)]
        model: Option<String>,
    },
    /// Training run summaries or one run detail
    Training {
        /// Optional run ID
        id: Option<String>,
        /// Return full events for the run ID
        #[arg(long)]
        events: bool,
    },
    /// Filesystem, binary, kernel-cache, lock, and log diagnostics
    Diagnostics,
    /// Tail known hipfire logs
    Logs {
        /// Number of lines per log file
        #[arg(long, default_value_t = 120)]
        lines: usize,
    },
    /// GET an arbitrary admin/server path, e.g. /admin/training/runs
    Get {
        /// Absolute or relative server path
        path: String,
    },
    /// Manage API keys for /v1/* and /sdapi/* (needed when api_auth_mode=required)
    #[command(subcommand)]
    Keys(KeysCommand),
    /// Set the /admin console password (argon2id hash -> ~/.hipfire/admin.passwd)
    SetPassword {
        /// New password. If omitted, read once from stdin (no echo when a TTY).
        password: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
pub enum KeysCommand {
    /// List keys: label, id, user, scopes, expiry, state
    List {
        /// Include revoked and expired keys
        #[arg(long)]
        all: bool,
    },
    /// Create a key. The secret is shown once: printed, or written to --out
    Create {
        /// Label, e.g. the client that will use it
        label: String,
        /// User the key belongs to; created if missing
        #[arg(long, default_value = "hipfire-clients")]
        user: String,
        /// Comma-separated scopes: text, embeddings, images, training
        #[arg(long, default_value = "text,embeddings,images", value_delimiter = ',')]
        scopes: Vec<String>,
        /// Days until it expires (server default: 90)
        #[arg(long)]
        days: Option<u64>,
        /// Write the secret to this new file (mode 600) instead of printing it
        #[arg(long)]
        out: Option<std::path::PathBuf>,
    },
    /// Revoke a key by id, or by label when exactly one active key has it
    Revoke { key: String },
}

pub async fn run(args: AdminArgs, config: HipfireConfig) -> anyhow::Result<()> {
    let client = AdminClient::new(args.host, args.port, &config);
    let value = match args.command {
        AdminCommand::Status => {
            let health = client.get("/health").await?;
            let diagnostics = client.get("/admin/diagnostics").await?;
            let models = client.get("/admin/models/registry").await?;
            let training = client.get("/admin/training/runs").await?;
            json!({
                "base_url": client.base_url,
                "health": health,
                "diagnostics": diagnostics,
                "models": models,
                "training": training,
            })
        }
        AdminCommand::Chat {
            model,
            system,
            max_tokens,
            temperature,
            top_p,
            text,
            prompt,
        } => {
            let mut messages = Vec::new();
            if let Some(system) = system {
                messages.push(json!({"role": "system", "content": system}));
            }
            messages.push(json!({"role": "user", "content": prompt.join(" ")}));

            let mut body = json!({
                "stream": false,
                "messages": messages,
            });
            if let Some(model) = model {
                body["model"] = json!(model);
            }
            if let Some(max_tokens) = max_tokens {
                body["max_tokens"] = json!(max_tokens);
            }
            if let Some(temperature) = temperature {
                body["temperature"] = json!(temperature);
            }
            if let Some(top_p) = top_p {
                body["top_p"] = json!(top_p);
            }

            let value = client.post_json("/v1/chat/completions", &body).await?;
            if text {
                println!("{}", assistant_text(&value).unwrap_or_default());
                return Ok(());
            }
            value
        }
        AdminCommand::Health => client.get("/health").await?,
        AdminCommand::Models => client.get("/admin/models/registry").await?,
        AdminCommand::Config { model } => {
            let path = match model {
                Some(model) => {
                    let model = resolve_model_display_tag(&model, &config);
                    format!("/admin/config/resolved?model={}", url_encode(&model))
                }
                None => "/admin/config/resolved".to_string(),
            };
            client.get(&path).await?
        }
        AdminCommand::Training { id, events } => match (id, events) {
            (Some(id), true) => {
                client
                    .get(&format!(
                        "/admin/training/runs/{}/events",
                        url_encode_path_segment(&id)
                    ))
                    .await?
            }
            (Some(id), false) => {
                client
                    .get(&format!(
                        "/admin/training/runs/{}",
                        url_encode_path_segment(&id)
                    ))
                    .await?
            }
            (None, _) => client.get("/admin/training/runs").await?,
        },
        AdminCommand::Diagnostics => client.get("/admin/diagnostics").await?,
        AdminCommand::Logs { lines } => {
            client
                .get(&format!("/admin/logs?lines={}", lines.clamp(1, 1000)))
                .await?
        }
        AdminCommand::Get { path } => client.get(&normalize_path(&path)).await?,
        AdminCommand::Keys(command) => return run_keys(&client, command).await,
        AdminCommand::SetPassword { password } => {
            let password = match password {
                Some(password) => password,
                None => read_password_interactive()?,
            };
            if password.is_empty() {
                anyhow::bail!("password must not be empty");
            }
            hipfire_config::set_admin_password(&password)
                .map_err(|err| anyhow::anyhow!("failed to write admin password: {err}"))?;
            println!(
                "admin password set ({})",
                hipfire_config::admin_password_path().display()
            );
            return Ok(());
        }
    };
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

async fn run_keys(client: &AdminClient, command: KeysCommand) -> anyhow::Result<()> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    match command {
        KeysCommand::List { all } => {
            println!("LABEL\tID\tUSER\tSCOPES\tEXPIRES\tSTATE");
            for (user, key) in client.all_keys().await? {
                let state = key_state(&key, now);
                if all || state == "active" {
                    println!(
                        "{}\t{}\t{}\t{}\t{}\t{state}",
                        key["label"].as_str().unwrap_or(""),
                        key["id"].as_str().unwrap_or(""),
                        user["name"].as_str().unwrap_or(""),
                        key["scopes"].as_array().map_or(String::new(), |s| s
                            .iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(",")),
                        utc_date(key["expires_at"].as_u64().unwrap_or(0)),
                    );
                }
            }
        }
        KeysCommand::Create {
            label,
            user,
            scopes,
            days,
            out,
        } => {
            // Refuse before minting: a secret that cannot be stored is lost.
            let file = out
                .as_ref()
                .map(|path| {
                    use std::os::unix::fs::OpenOptionsExt;
                    std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .mode(0o600)
                        .open(path)
                        .map_err(|err| anyhow::anyhow!("{}: {err}", path.display()))
                })
                .transpose()?;
            let users = client.list_all("/admin/access/users").await?;
            let user_id = match users.iter().find(|u| u["name"] == user.as_str()) {
                Some(u) => u["id"].as_str().unwrap_or_default().to_string(),
                None => client
                    .post_json("/admin/access/users", &json!({ "name": user }))
                    .await?["id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
            };
            let mut body = json!({ "label": label, "scopes": scopes });
            if let Some(days) = days {
                body["expires_at"] = json!(now + days * 86_400);
            }
            let created = client
                .post_json(
                    &format!(
                        "/admin/access/users/{}/tokens",
                        url_encode_path_segment(&user_id)
                    ),
                    &body,
                )
                .await?;
            let secret = created["secret"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("server returned no secret"))?;
            let expires = utc_date(created["token"]["expires_at"].as_u64().unwrap_or(0));
            match (file, out) {
                (Some(mut file), Some(path)) => {
                    use std::io::Write;
                    writeln!(file, "{secret}")?;
                    eprintln!(
                        "key {label} (expires {expires}) written to {}",
                        path.display()
                    );
                }
                _ => {
                    eprintln!("key {label} (expires {expires}); shown once:");
                    println!("{secret}");
                }
            }
        }
        KeysCommand::Revoke { key } => {
            let keys = client.all_keys().await?;
            let matches: Vec<&Value> = keys
                .iter()
                .map(|(_, k)| k)
                .filter(|k| {
                    k["id"] == key.as_str()
                        || (k["label"] == key.as_str() && key_state(k, now) == "active")
                })
                .collect();
            let [target] = matches[..] else {
                anyhow::bail!(
                    "{} keys match {key:?}; use an id from `hipfire admin keys list --all`",
                    matches.len()
                );
            };
            let id = target["id"].as_str().unwrap_or_default();
            client
                .delete(&format!(
                    "/admin/access/tokens/{}",
                    url_encode_path_segment(id)
                ))
                .await?;
            println!("revoked {} ({id})", target["label"].as_str().unwrap_or(""));
        }
    }
    Ok(())
}

fn key_state(key: &Value, now: u64) -> &'static str {
    if !key["revoked_at"].is_null() {
        "revoked"
    } else if key["expires_at"].as_u64().is_some_and(|t| t <= now) {
        "expired"
    } else {
        "active"
    }
}

/// `YYYY-MM-DD` (UTC) for a Unix time.
fn utc_date(secs: u64) -> String {
    // Civil-from-days (Howard Hinnant), proleptic Gregorian.
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

struct AdminClient {
    base_url: String,
    http: reqwest::Client,
    /// Local admin bearer secret, if present, so same-box calls to gated
    /// `/admin/*` endpoints authenticate without a browser login.
    secret: Option<String>,
}

impl AdminClient {
    fn new(host: Option<String>, port: Option<u16>, config: &HipfireConfig) -> Self {
        let host = host.unwrap_or_else(|| probe_host_for(&config.host));
        let port = port.unwrap_or(config.port);
        Self {
            base_url: base_url_for(&host, port),
            http: reqwest::Client::new(),
            secret: hipfire_config::read_admin_secret(),
        }
    }

    fn authed(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.secret {
            Some(secret) => builder.bearer_auth(secret),
            None => builder,
        }
    }

    async fn get(&self, path: &str) -> anyhow::Result<Value> {
        let url = format!("{}{}", self.base_url, normalize_path(path));
        let response = self.authed(self.http.get(&url)).send().await?;
        let status = response.status();
        let text = response.text().await?;
        if !status.is_success() {
            anyhow::bail!("GET {url} failed with {status}: {text}");
        }
        serde_json::from_str(&text)
            .map_err(|err| anyhow::anyhow!("GET {url}: JSON parse error: {err}; body: {text}"))
    }

    /// Every item of a paged `{items, next_cursor}` admin list.
    async fn list_all(&self, path: &str) -> anyhow::Result<Vec<Value>> {
        let mut items = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let page = match &cursor {
                Some(c) => {
                    self.get(&format!("{path}?cursor={}", url_encode(c)))
                        .await?
                }
                None => self.get(path).await?,
            };
            items.extend(page["items"].as_array().cloned().unwrap_or_default());
            match page["next_cursor"].as_str() {
                Some(next) => cursor = Some(next.to_string()),
                None => return Ok(items),
            }
        }
    }

    /// `(user, key)` for every key of every user.
    async fn all_keys(&self) -> anyhow::Result<Vec<(Value, Value)>> {
        let mut out = Vec::new();
        for user in self.list_all("/admin/access/users").await? {
            let id = url_encode_path_segment(user["id"].as_str().unwrap_or_default());
            for key in self
                .list_all(&format!("/admin/access/users/{id}/tokens"))
                .await?
            {
                out.push((user.clone(), key));
            }
        }
        Ok(out)
    }

    async fn delete(&self, path: &str) -> anyhow::Result<()> {
        let url = format!("{}{}", self.base_url, normalize_path(path));
        let response = self.authed(self.http.delete(&url)).send().await?;
        let status = response.status();
        if !status.is_success() {
            anyhow::bail!(
                "DELETE {url} failed with {status}: {}",
                response.text().await?
            );
        }
        Ok(())
    }

    async fn post_json(&self, path: &str, body: &Value) -> anyhow::Result<Value> {
        let url = format!("{}{}", self.base_url, normalize_path(path));
        let response = self.authed(self.http.post(&url).json(body)).send().await?;
        let status = response.status();
        let text = response.text().await?;
        if !status.is_success() {
            anyhow::bail!("POST {url} failed with {status}: {text}");
        }
        serde_json::from_str(&text)
            .map_err(|err| anyhow::anyhow!("POST {url}: JSON parse error: {err}; body: {text}"))
    }
}

fn probe_host_for(host: &str) -> String {
    match host {
        "0.0.0.0" | "" => "127.0.0.1".into(),
        "::" => "::1".into(),
        other => other.to_string(),
    }
}

fn normalize_path(path: &str) -> String {
    if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    }
}

fn base_url_for(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("http://[{host}]:{port}")
    } else {
        format!("http://{host}:{port}")
    }
}

fn url_encode(value: &str) -> String {
    let mut encoded = String::new();
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char);
            }
            _ => encoded.push_str(&format!("%{byte:02X}")),
        }
    }
    encoded
}

fn resolve_model_display_tag(model: &str, config: &HipfireConfig) -> String {
    find_model(model, config)
        .map(|path| model_display_name(&path))
        .unwrap_or_else(|| model.to_string())
}

fn url_encode_path_segment(value: &str) -> String {
    url_encode(value)
}

/// Read a password without echoing. On a TTY, prompt twice and confirm; when
/// stdin is piped (`echo pw | hipfire admin set-password`), read one line.
fn read_password_interactive() -> anyhow::Result<String> {
    use std::io::IsTerminal;
    if std::io::stdin().is_terminal() {
        let first = rpassword::prompt_password("New /admin password: ")?;
        let confirm = rpassword::prompt_password("Confirm password: ")?;
        if first != confirm {
            anyhow::bail!("passwords did not match");
        }
        Ok(first)
    } else {
        // Piped (e.g. `echo pw | hipfire admin set-password`): not a terminal,
        // so no echo to suppress — read one line with std and strip the EOL.
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        Ok(line.trim_end_matches(['\n', '\r']).to_string())
    }
}

fn assistant_text(value: &Value) -> Option<&str> {
    value
        .get("choices")?
        .get(0)?
        .get("message")?
        .get("content")?
        .as_str()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_bind_all_to_loopback_for_client() {
        assert_eq!(probe_host_for("0.0.0.0"), "127.0.0.1");
        assert_eq!(probe_host_for("::"), "::1");
        assert_eq!(probe_host_for("192.168.1.2"), "192.168.1.2");
    }

    #[test]
    fn builds_ipv4_and_ipv6_base_urls() {
        assert_eq!(base_url_for("127.0.0.1", 11435), "http://127.0.0.1:11435");
        assert_eq!(base_url_for("::1", 11435), "http://[::1]:11435");
    }

    #[test]
    fn formats_utc_dates() {
        assert_eq!(utc_date(0), "1970-01-01");
        assert_eq!(utc_date(951_782_400), "2000-02-29");
        assert_eq!(utc_date(1_805_465_152), "2027-03-19");
    }

    #[test]
    fn normalizes_admin_paths() {
        assert_eq!(normalize_path("health"), "/health");
        assert_eq!(normalize_path("/admin/logs"), "/admin/logs");
    }

    #[test]
    fn encodes_admin_query_values_and_path_segments() {
        assert_eq!(url_encode("qwen3.5:9b"), "qwen3.5%3A9b");
        assert_eq!(url_encode_path_segment("run/a b"), "run%2Fa%20b");
    }

    #[test]
    fn extracts_assistant_text_from_chat_completion() {
        let payload = json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "pong"
                }
            }]
        });

        assert_eq!(assistant_text(&payload), Some("pong"));
    }
}
