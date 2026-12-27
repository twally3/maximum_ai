use super::*;

#[test]
fn round_trip_preserves_unicode_escapes_and_exact_numbers() -> Result<()> {
    let value = parse(
        r#"{
        "text": "声 \ud834\udd1e\n\t\u0000\"\\",
        "seed": 18446744073709551615,
        "options": [null, true, false, -1.25e+2]
    }"#,
    )?;
    assert_eq!(value.get("text")?.string()?, "声 𝄞\n\t\0\"\\");
    assert_eq!(value.get("seed")?.u64()?, u64::MAX);
    assert_eq!(value.get("options")?.array()?[3].f64()?, -125.);
    assert_eq!(parse(&stringify(&value))?, value);
    Ok(())
}

#[test]
fn malformed_values_and_duplicate_keys_are_rejected() {
    for text in [
        r#"{"a":1,"\u0061":2}"#,
        "[1,]",
        "1 2",
        "01",
        "-.",
        "1e+",
        "1e400",
        r#""\uD800""#,
        r#""\uDC00""#,
        r#""\uD800\u0041""#,
        r#""\x""#,
        "\"\n\"",
    ] {
        assert!(parse(text).is_err(), "{text:?}");
    }
}

#[test]
fn nested_arrays_respect_the_depth_limit() {
    let nested = |depth| format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
    assert!(parse(&nested(128)).is_ok());
    assert!(parse(&nested(129)).is_err());
}
