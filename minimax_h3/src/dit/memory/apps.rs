//! Observe a fixed cohort from the parent so sampling cannot delay the
//! child's watchdog. Limit output to app names and aggregate counters.
use std::{
    collections::BTreeMap,
    process::{Command, ExitStatus},
    time::{Duration, Instant},
};

unsafe extern "C" {
    fn h3_app_memory(pid: i32, start: &mut u64, rss: &mut u64, footprint: &mut u64) -> bool;
}

#[derive(Default)]
struct Process {
    pid: i32,
    start: u64,
    rss: u64,
    footprint: u64,
}

impl Process {
    fn read(pid: i32) -> Option<Self> {
        let mut p = Self {
            pid,
            ..Self::default()
        };
        unsafe { h3_app_memory(pid, &mut p.start, &mut p.rss, &mut p.footprint) }.then_some(p)
    }
}

fn group(path: &str) -> Option<&str> {
    let (bundle, _) = path.split_once(".app/")?;
    let name = bundle.rsplit('/').next()?;
    if path.to_ascii_lowercase().contains("codex") {
        Some("Codex")
    } else {
        Some(name)
    }
}

type Groups = BTreeMap<String, Vec<Process>>;

fn baseline() -> native::Result<Groups> {
    // macOS ps defaults to this user. Include processes without a terminal.
    // Use executable paths only, never command-line arguments.
    let ps = Command::new("/bin/ps")
        .args(["-x", "-o", "pid=,comm="])
        .output()?;
    if !ps.status.success() {
        return Err(native::invalid("cannot enumerate apps"));
    }
    let mut apps = Groups::new();
    for line in String::from_utf8_lossy(&ps.stdout).lines() {
        let Some((pid, path)) = line.trim().split_once(char::is_whitespace) else {
            continue;
        };
        if let Some(name) = group(path.trim_start())
            && let Some(p) = Process::read(pid.parse()?)
        {
            apps.entry(name.to_owned()).or_default().push(p);
        }
    }
    if apps.is_empty() {
        return Err(native::invalid("no readable app memory counters"));
    }
    let mut groups = Groups::new();
    for (name, processes) in apps {
        let size = processes.iter().map(|p| p.rss).sum::<u64>();
        let label = if size >= 100 << 20 || matches!(name.as_str(), "Codex" | "ChatGPT") {
            name
        } else {
            "Other apps".to_owned()
        };
        groups.entry(label).or_default().extend(processes);
    }
    Ok(groups)
}

fn report(groups: &Groups, time: f64, label: &str) {
    let mut line = format!("Apps {label} t={time:.3}s");
    for (name, processes) in groups {
        let mut matched = 0;
        let (mut rss, mut base, mut footprint) = (0, 0, 0);
        for p in processes {
            if let Some(current) = Process::read(p.pid)
                && current.start == p.start
            {
                matched += 1;
                base += p.rss;
                rss += current.rss;
                footprint += current.footprint;
            }
        }
        let mib = |n: u64| n as f64 / 1048576.;
        use std::fmt::Write;
        write!(
            line,
            " | {name} {matched}/{} RSS {:.1} (base {:.1}) footprint {:.1} MiB",
            processes.len(),
            mib(rss),
            mib(base),
            mib(footprint)
        )
        .unwrap();
    }
    eprintln!("{line}");
}

pub(super) fn run(command: &mut Command) -> native::Result<ExitStatus> {
    let groups = baseline()?;
    report(&groups, 0., "before");
    let start = Instant::now();
    let mut child = command.spawn()?;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        report(&groups, start.elapsed().as_secs_f64(), "during");
        std::thread::sleep(Duration::from_millis(250));
    };
    std::thread::sleep(Duration::from_secs(2));
    report(&groups, start.elapsed().as_secs_f64(), "after");
    Ok(status)
}

#[test]
fn group_helpers_by_app() {
    assert_eq!(
        group("/Applications/ChatGPT.app/Contents/MacOS/ChatGPT"),
        Some("ChatGPT")
    );
    assert_eq!(
        group("/Applications/ChatGPT.app/Contents/Resources/codex"),
        Some("Codex")
    );
    assert_eq!(
        group("/Applications/Sample App.app/Contents/Helpers/Sub.app/MacOS/Sub"),
        Some("Sample App")
    );
    assert_eq!(group("/bin/ps"), None);
}

#[test]
#[ignore = "reads local app memory counters"]
fn app_counters() -> native::Result<()> {
    report(&baseline()?, 0., "check");
    Ok(())
}
