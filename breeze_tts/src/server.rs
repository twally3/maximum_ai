//! Small HTTP/1.1 server for local inference. One request per connection.
use breeze_tts::*;
use native::{invalid, json};
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    sync::Mutex,
    time::Duration,
};

type Fields = HashMap<String, Vec<u8>>;
fn param<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split(';').skip(1).find_map(|s| {
        let (k, v) = s.trim().split_once('=')?;
        k.eq_ignore_ascii_case(key).then(|| v.trim_matches('"'))
    })
}
fn header<'a>(lines: &'a str, key: &str) -> Option<&'a str> {
    lines.lines().find_map(|s| {
        let (k, v) = s.split_once(':')?;
        k.eq_ignore_ascii_case(key).then(|| v.trim())
    })
}
fn url_decode(s: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut bytes = s.bytes();
    while let Some(c) = bytes.next() {
        out.push(match c {
            b'+' => b' ',
            b'%' => {
                let mut digit = || {
                    bytes
                        .next()
                        .and_then(|x| (x as char).to_digit(16))
                        .ok_or_else(|| invalid("invalid form escape"))
                };
                (digit()? * 16 + digit()?) as u8
            }
            _ => c,
        });
    }
    Ok(out)
}
fn form(content_type: &str, body: &[u8]) -> Result<Fields> {
    let mut fields = Fields::new();
    if content_type.starts_with("application/x-www-form-urlencoded") {
        for item in std::str::from_utf8(body)?.split('&') {
            let (key, value) = item.split_once('=').ok_or_else(|| invalid("bad form"))?;
            fields.insert(String::from_utf8(url_decode(key)?)?, url_decode(value)?);
        }
        return Ok(fields);
    }
    let boundary = param(content_type, "boundary")
        .filter(|x| !x.is_empty() && x.len() <= 70)
        .ok_or_else(|| invalid("missing multipart boundary"))?;
    let delimiter = format!("\r\n--{boundary}");
    let mut rest = body
        .strip_prefix(&delimiter.as_bytes()[2..])
        .ok_or_else(|| invalid("invalid multipart body"))?;
    while !rest.starts_with(b"--") {
        rest = rest
            .strip_prefix(b"\r\n")
            .ok_or_else(|| invalid("invalid multipart delimiter"))?;
        let split = rest
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or_else(|| invalid("missing part headers"))?;
        let disposition = header(std::str::from_utf8(&rest[..split])?, "Content-Disposition")
            .ok_or_else(|| invalid("missing disposition"))?;
        let name = param(disposition, "name").ok_or_else(|| invalid("missing field name"))?;
        let data = &rest[split + 4..];
        let end = data
            .windows(delimiter.len())
            .position(|w| w == delimiter.as_bytes())
            .ok_or_else(|| invalid("missing closing boundary"))?;
        if !(name == "ref_audio" && param(disposition, "filename") == Some("")) {
            fields.insert(name.into(), data[..end].to_vec());
        }
        rest = &data[end + delimiter.len()..];
    }
    Ok(fields)
}
fn parse_texts(s: &str) -> Result<Vec<String>> {
    let value = json::parse(s)?;
    let texts = value.array()?;
    if !(1..=MAX_BATCH).contains(&texts.len()) {
        return Err(invalid("expected 1 to 128 texts"));
    }
    texts
        .iter()
        .map(|v| {
            let s = v.string()?;
            if s.trim().is_empty() {
                return Err(invalid("empty batch item"));
            }
            Ok(s.into())
        })
        .collect()
}
fn pcm(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|x| ((x.clamp(-1., 1.) * 32767.) as i16).to_le_bytes())
        .collect()
}
fn response(
    socket: &mut TcpStream,
    status: &str,
    mime: &str,
    headers: &str,
    body: &[u8],
) -> Result<()> {
    write!(
        socket,
        "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n",
        body.len()
    )?;
    socket.write_all(body)?;
    Ok(())
}
fn error(socket: &mut TcpStream, status: &str, detail: &str) -> Result<()> {
    let body = json::stringify(&json::object([("detail", detail.into())]));
    response(socket, status, "application/json", "", body.as_bytes())
}
const AUDIO_HEADERS: &str =
    "X-Sample-Rate: 24000\r\nX-Sample-Format: s16le\r\nCache-Control: no-store\r\n";
fn handle(
    s: &mut TcpStream,
    slot: &Mutex<Breeze>,
    started: &mut bool,
    chunk_frames: usize,
) -> Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    s.set_write_timeout(Some(Duration::from_secs(30)))?;
    let mut reader = BufReader::new(&*s);
    let mut headers = String::new();
    loop {
        let start = headers.len();
        if start >= 16384
            || reader
                .by_ref()
                .take((16384 - start) as u64)
                .read_line(&mut headers)?
                == 0
        {
            return Err(invalid("incomplete or oversized request"));
        }
        if headers[start..] == "\r\n"[..] {
            break;
        }
    }
    let mut parts = headers.split_whitespace();
    let method = parts.next().unwrap_or("");
    let route = parts.next().unwrap_or("").split('?').next().unwrap();
    let batch = match (method, route) {
        ("GET", "/health") => {
            return response(
                s,
                "200 OK",
                "application/json",
                "",
                br#"{"status":"ok","sample_rate":24000}"#,
            );
        }
        ("GET", "/v1/model") => {
            let info = format!(
                r#"{{"frame_rate":12.5,"model_digest":"{}","max_new_tokens":{MAX_FRAMES},"max_batch_texts":{MAX_BATCH}}}"#,
                releases::MODEL_DIGEST
            );
            return response(s, "200 OK", "application/json", "", info.as_bytes());
        }
        ("POST", "/v1/audio/speech") => false,
        ("POST", "/v1/audio/speech/batch") => true,
        _ => return error(s, "404 Not Found", "unknown route"),
    };
    let len = header(&headers, "content-length")
        .ok_or_else(|| invalid("Content-Length required"))?
        .parse::<usize>()?;
    if len > 32 * 1024 * 1024 {
        return error(s, "413 Payload Too Large", "32 MiB form limit");
    }
    if header(&headers, "transfer-encoding").is_some() {
        return Err(invalid("use a fixed-length request body"));
    }
    if header(&headers, "expect") == Some("100-continue") {
        (&*s).write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let mut body = vec![0; len];
    reader.read_exact(&mut body)?;
    let Ok(model) = slot.try_lock() else {
        return error(
            s,
            "409 Conflict",
            "An inference request is already running.",
        );
    };
    let fields = form(header(&headers, "content-type").unwrap_or(""), &body)?;
    let field = |key: &str| -> Result<&str> {
        Ok(std::str::from_utf8(
            fields.get(key).map(Vec::as_slice).unwrap_or_default(),
        )?)
    };
    let mut g = Generation::default();
    if fields.contains_key("seed") {
        g.seed = field("seed")?.parse()?;
    }
    if fields.contains_key("cfg_scale") {
        g.cfg_scale = field("cfg_scale")?.parse()?;
    }
    if !g.cfg_scale.is_finite() || g.cfg_scale <= 0. {
        return Err(invalid("cfg_scale must be positive"));
    }
    if fields.contains_key("max_new_tokens") {
        g.max_new_tokens = field("max_new_tokens")?
            .parse::<i64>()?
            .clamp(1, MAX_FRAMES as i64) as usize;
    }
    let texts = if batch {
        parse_texts(field("texts")?)?
    } else {
        vec![field("text")?.into()]
    };
    let transcript = field("ref_text")?.trim();
    if fields.contains_key("ref_audio") == transcript.is_empty() {
        return Err(invalid("ref_audio and ref_text must be provided together"));
    }
    let reference = if let Some(audio) = fields.get("ref_audio") {
        if audio.is_empty() {
            return Err(invalid("empty reference audio"));
        }
        Some(model.reference(&Audio::from_bytes(audio)?, transcript)?)
    } else {
        None
    };
    let mut requests = Vec::new();
    for text in texts {
        let mut r = Request::new(text);
        r.instruction = field("instruction")?.trim().into();
        r.reference = reference.clone();
        r.validate(&g)?;
        requests.push(r);
    }
    if batch {
        let audio = model.batch(&requests, &g)?;
        let sizes = audio
            .iter()
            .map(|a| (a.samples.len() * 2).to_string())
            .collect::<Vec<_>>()
            .join(",");
        let total: usize = audio.iter().map(|a| a.samples.len() * 2).sum();
        *started = true;
        write!(
            s,
            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {total}\r\nConnection: close\r\n{AUDIO_HEADERS}X-Segment-Bytes: {sizes}\r\n\r\n"
        )?;
        for segment in audio {
            s.write_all(&pcm(&segment.samples))?;
        }
    } else {
        let mut begin = |s: &mut TcpStream| -> Result<()> {
            if !*started {
                *started = true;
                write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n{AUDIO_HEADERS}\r\n"
                )?;
            }
            Ok(())
        };
        let mut trace =
            (std::env::var("BREEZE_DEBUG_TOKEN_HASH").as_deref() == Ok("1")).then(Vec::new);
        let result = model.stream_chunks(&requests[0], &g, chunk_frames, |frames, audio| {
            if let Some(bytes) = &mut trace {
                bytes.extend(
                    frames
                        .as_flattened()
                        .iter()
                        .flat_map(|&id| (id as i64).to_le_bytes()),
                );
            }
            begin(s)?;
            let data = pcm(audio);
            write!(s, "{:x}\r\n", data.len())?;
            s.write_all(&data)?;
            s.write_all(b"\r\n")?;
            Ok(())
        });
        if let Some(bytes) = trace {
            eprintln!(
                "breeze token trace: seed={} frames={} sha256={}",
                g.seed,
                bytes.len() / 128,
                checkpoints::sha256_reader(bytes.as_slice())?
            );
        }
        result?;
        begin(s)?;
        s.write_all(b"0\r\n\r\n")?;
    }
    Ok(())
}
pub fn serve(model: Breeze, host: &str, port: u16, chunk_frames: usize) -> Result<()> {
    let listener = TcpListener::bind((host, port))?;
    eprintln!("listening on http://{}", listener.local_addr()?);
    let slot = Mutex::new(model);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for connection in listener.incoming() {
                    let Ok(mut s) = connection else { break };
                    let mut started = false;
                    if let Err(e) = handle(&mut s, &slot, &mut started, chunk_frames)
                        && !started
                    {
                        let _ = error(&mut s, "400 Bad Request", &e.to_string());
                    }
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary_multipart_and_escaped_forms() -> Result<()> {
        let data=b"--abc\r\nContent-Disposition: form-data; name=\"ref_audio\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n\x00\xff\r\n--abc\r\nContent-Disposition: form-data; name=\"text\"\r\n\r\nHello\r\n--abc--\r\n";
        let f = form("multipart/form-data; boundary=\"abc\"", data)?;
        assert_eq!(f["ref_audio"], [0, 255]);
        assert_eq!(f["text"], b"Hello");
        assert_eq!(
            form(
                "application/x-www-form-urlencoded",
                b"text=%5B%E7%AC%91%5D+Test"
            )?["text"],
            "[笑] Test".as_bytes()
        );
        assert!(
            form(
                "multipart/form-data; boundary=abc",
                &data[..data.len() - 10]
            )
            .is_err()
        );
        assert!(url_decode("bad%").is_err());
        Ok(())
    }
    #[test]
    fn limits_and_pcm() {
        for data in ["[]", "{}", "[false]", "[\" \"]", "null"] {
            assert!(parse_texts(data).is_err());
        }
        for count in [128, 129] {
            let data = format!("[{}]", vec!["\"a\""; count].join(","));
            assert_eq!(parse_texts(&data).is_ok(), count == 128);
        }
        assert_eq!(pcm(&[-2., 0., 0.5, 2.]), [1, 128, 0, 0, 255, 63, 255, 127]);
    }
}
