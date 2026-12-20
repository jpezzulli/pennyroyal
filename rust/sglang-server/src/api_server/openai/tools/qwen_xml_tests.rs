use super::{
    apply_tool_calling_jail, parse_chat_tool_calls,
    tests::{choice, stream_done, stream_item},
};
use dynamo_parsers::ToolDefinition;
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk,
    ChatCompletionToolChoiceOption as Choice, FinishReason as Finish,
};
use futures::{StreamExt, stream};
use serde_json::{Value, json};

const PARSER: &str = "qwen3_coder";

fn arguments(call: &ChatCompletionMessageToolCallChunk) -> Value {
    let function = call.function.as_ref().unwrap();
    assert_eq!(function.name.as_deref(), Some("write_stdin"));
    serde_json::from_str(function.arguments.as_deref().unwrap()).unwrap()
}

fn write_stdin() -> ToolDefinition {
    ToolDefinition {
        name: "write_stdin".into(),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "chars": {"type": "string"},
                "session_id": {"type": "integer"},
                "repositories": {"anyOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"type": "string"}},
                    {"type": "null"}
                ]}
            }
        })),
        strict: None,
    }
}

fn call(chars: &str, repos: &str) -> String {
    format!(
        "<tool_call>\n<function=write_stdin>\n<parameter=session_id>\n7\n</parameter>\n\
         <parameter=chars>\n{chars}\n</parameter>\n<parameter=repositories>\n{repos}\n</parameter>\n\
         </function>\n</tool_call>"
    )
}

fn cases() -> Vec<(String, Value)> {
    [
        ("NULL", "123", json!("123")),
        ("\n", "[123]", json!("[123]")),
        ("   ", "{}", json!("{}")),
        (
            "  &amp; &lt; &gt; &#39; &quot;  ",
            r#"["a","b"]"#,
            json!(["a", "b"]),
        ),
        ("  λ\n😀\t", "NULL", Value::Null),
        (r#"["foo"]"#, " [1, ", json!(" [1, ")),
        ("", "  text  ", json!("  text  ")),
    ]
    .into_iter()
    .map(|(chars, repos, expected)| {
        (
            call(chars, repos),
            json!({"chars": chars, "session_id": 7, "repositories": expected}),
        )
    })
    .collect()
}

#[tokio::test]
async fn unary_preserves_literal_and_structured_arguments() {
    let (xml, expected): (Vec<_>, Vec<_>) = cases().into_iter().unzip();
    let (text, calls) = parse_chat_tool_calls(
        format!("Before {}", xml.join("\n")),
        Some(PARSER),
        Some(&[write_stdin()]),
        true,
    )
    .await;
    assert_eq!(text, "Before ");
    let actual: Vec<Value> = calls
        .unwrap()
        .into_iter()
        .map(|call| {
            assert_eq!(call.function.name, "write_stdin");
            serde_json::from_str(&call.function.arguments).unwrap()
        })
        .collect();
    assert_eq!(actual, expected);
}

#[tokio::test]
async fn jail_preserves_literal_and_structured_arguments_across_chunk_boundaries() {
    let (xml, expected): (Vec<_>, Vec<_>) = cases().into_iter().unzip();
    let source = xml.join("\n");
    for mut chunks in [
        vec![stream_item(&source, None)],
        source
            .chars()
            .map(|c| stream_item(&c.to_string(), None))
            .collect(),
    ] {
        chunks.push(stream_done(Finish::Stop));
        let items: Vec<_> = apply_tool_calling_jail(
            Some(PARSER.into()),
            Some(Choice::Auto),
            Some(vec![write_stdin()]),
            false,
            stream::iter(chunks),
            true,
        )
        .collect()
        .await;
        let mut actual = vec![];
        for item in &items {
            for call in choice(item).delta.tool_calls.iter().flatten() {
                assert_eq!(call.index as usize, actual.len());
                actual.push(arguments(call));
            }
        }
        assert_eq!(actual, expected);
        assert_eq!(
            choice(items.last().unwrap()).finish_reason,
            Some(Finish::ToolCalls)
        );
    }
}

#[tokio::test]
async fn structured_unions_require_a_matching_shape() {
    let location = json!({
        "type":"object", "properties":{"city":{"type":"string"}}, "required":["city"],
        "additionalProperties": false
    });
    let named = json!({"oneOf":[{"$ref":"#/$defs/location"},{"type":"string"}]});
    let mut tool = write_stdin();
    tool.parameters.as_mut().unwrap()["$defs"] = json!({"location":location});
    for (schema, raw, expected) in [
        (
            named.clone(),
            r#"{"city":"A &amp; B"}"#,
            json!({"city":"A &amp; B"}),
        ),
        (named.clone(), r#"{"city":1}"#, json!(r#"{"city":1}"#)),
        (named, "{}", json!("{}")),
        (
            json!({"oneOf":[{"type":"string"},location,{"type":"object"}]}),
            r#"{"city":"Paris"}"#,
            json!(r#"{"city":"Paris"}"#),
        ),
        (
            json!({"anyOf":[{"type":"string"},{"type":"array","minItems":1}]}),
            "[]",
            json!("[]"),
        ),
        (
            json!({"anyOf":[{"type":"string"},{"$ref":"https://example.invalid/"}]}),
            "[]",
            json!("[]"),
        ),
        (
            json!({"anyOf":[{"type":"string"},{"type":"array"}]}),
            "[1e309]",
            json!("[1e309]"),
        ),
        (
            json!({"anyOf":[{"type":"string"},{"type":"array"}],"not":{"type":"array"}}),
            "[]",
            json!("[]"),
        ),
        (
            json!({"anyOf":[{"type":"array"},{"type":"null"}]}),
            "[1,2]",
            json!([1, 2]),
        ),
        (
            json!({"type":"object"}),
            r#"{"data":"&amp;"}"#,
            json!({"data":"&amp;"}),
        ),
    ] {
        tool.parameters.as_mut().unwrap()["properties"]["repositories"] = schema;
        let (_, calls) = parse_chat_tool_calls(
            call("test", raw),
            Some(PARSER),
            Some(std::slice::from_ref(&tool)),
            true,
        )
        .await;
        let args: Value = serde_json::from_str(&calls.unwrap()[0].function.arguments).unwrap();
        assert_eq!(args["repositories"], expected);
    }
}

#[tokio::test]
async fn jail_keeps_choice_boundaries_and_reasoning() {
    let mut trace = stream_item("", None);
    let delta = &mut trace.data.as_mut().unwrap().choices[0].delta;
    delta.reasoning_content = Some(call("ignored", "ignored"));
    delta.content = None;
    let mut chunks = vec![trace];
    for (idx, text, finish) in [
        (0, "Before <tool_c", None),
        (
            1,
            "<tool_call><function=write_stdin><parameter=chars> ",
            None,
        ),
        (
            0,
            "all><function=write_stdin><parameter=chars>NULL</parameter></function></tool_call>",
            Some(Finish::Stop),
        ),
        (
            1,
            " </parameter></function></tool_call>",
            Some(Finish::Stop),
        ),
    ] {
        let mut chunk = stream_item(text, finish);
        chunk.data.as_mut().unwrap().choices[0].index = idx;
        chunks.push(chunk);
    }
    let items: Vec<_> = apply_tool_calling_jail(
        Some(PARSER.into()),
        Some(Choice::Auto),
        Some(vec![write_stdin()]),
        true,
        stream::iter(chunks),
        true,
    )
    .collect()
    .await;
    let choices = items
        .iter()
        .flat_map(|item| &item.data.as_ref().unwrap().choices);
    let mut output = vec![];
    let mut reasoning = String::new();
    let mut prose = String::new();
    for item in choices {
        reasoning.push_str(item.delta.reasoning_content.as_deref().unwrap_or_default());
        if let Some(ChatCompletionMessageContent::Text(text)) = &item.delta.content {
            prose.push_str(text);
        }
        for call in item.delta.tool_calls.iter().flatten() {
            output.push((item.index, call.index, arguments(call)));
        }
    }
    assert_eq!(reasoning, call("ignored", "ignored"));
    assert_eq!(prose, "Before ");
    assert_eq!(
        output,
        [
            (0, 0, json!({"chars":"NULL"})),
            (1, 0, json!({"chars":"  "}))
        ]
    );
}

#[tokio::test]
async fn forced_json_does_not_reinterpret_literal_markup() {
    let literal = call("test", "[]");
    let json = json!([{"name":"write_stdin", "parameters":{"chars":literal}}]).to_string();
    let items: Vec<_> = apply_tool_calling_jail(
        Some(PARSER.into()),
        Some(Choice::Required),
        Some(vec![write_stdin()]),
        false,
        stream::iter([stream_item(&json, Some(Finish::Stop))]),
        true,
    )
    .collect()
    .await;
    let call = items
        .iter()
        .find_map(|item| choice(item).delta.tool_calls.as_ref())
        .unwrap();
    assert_eq!(arguments(&call[0])["chars"], literal);
}

#[tokio::test]
async fn named_jail_filters_before_indexing_and_drops_truncated_values() {
    let named =
        serde_json::from_value(json!({"type":"function","function":{"name":"write_stdin"}}))
            .unwrap();
    let rejected = call("no", "[]").replace("write_stdin", "another");
    let partial = "<tool_call><function=write_stdin><parameter=chars>incomplete";
    let chunks = [
        stream_item(&rejected, None),
        stream_item(&call("NULL", "[]"), None),
        stream_item(partial, None),
        stream_done(Finish::Length),
    ];
    let items: Vec<_> = apply_tool_calling_jail(
        Some(PARSER.into()),
        Some(named),
        Some(vec![write_stdin()]),
        true,
        stream::iter(chunks),
        true,
    )
    .collect()
    .await;
    let calls: Vec<_> = items
        .iter()
        .flat_map(|item| choice(item).delta.tool_calls.iter().flatten())
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].index, 0);
    assert_eq!(arguments(calls[0])["chars"], "NULL");
    let (text, calls) =
        parse_chat_tool_calls(partial.into(), Some(PARSER), Some(&[write_stdin()]), true).await;
    assert_eq!(text, partial);
    assert!(calls.is_none());
}

#[tokio::test]
async fn chat_leaves_literal_xml_untouched_when_tools_are_disabled_or_no_call_matches() {
    use super::super::{routes, test_utils::*};
    use std::sync::Arc;
    let xml = call("  &amp;  ", "[123]");
    for stream in [false, true] {
        for mode in ["absent", "none", "auto"] {
            let (senders, mock) = mock_scheduler();
            let mut state = app_state(senders);
            let inner = Arc::get_mut(&mut state).unwrap();
            inner.chat_formatter = Some(chatml_formatter());
            Arc::get_mut(&mut inner.server_args)
                .unwrap()
                .tool_call_parser = Some(PARSER.into());
            let mut body = json!({"model":"model","stream":stream,"messages":[{"role":"user","content":"hi"}]});
            if mode != "absent" {
                body["tool_choice"] = json!(mode);
                body["tools"] = json!([{"type":"function","function":{
                    "name":"write_stdin","parameters":write_stdin().parameters
                }}]);
            }
            let source = if mode == "auto" {
                "Use <parameter=chars> &amp; </parameter>."
            } else {
                &xml
            };
            let answer = source.to_owned();
            tokio::spawn(async move {
                let (rid, sink, _) = take_generate(&mock).await;
                sink.try_send(chunk(rid.as_str(), &answer, true)).unwrap();
            });
            let res = post_json(routes().with_state(state), "/v1/chat/completions", body).await;
            assert!(res.status().is_success(), "{mode}: {:?}", res.status());
            let text = if stream {
                let bytes = axum::body::to_bytes(res.into_body(), 65536).await.unwrap();
                std::str::from_utf8(&bytes).unwrap().lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str::<Value>(line).unwrap()["choices"][0]["delta"]["content"].as_str().unwrap_or_default().to_owned())
                    .collect::<String>()
            } else {
                body_json(res).await["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            };
            assert_eq!(text, source);
        }
    }
}

const EXAMPLE: &str =
    "Use <function=write_stdin><parameter=chars>NULL</parameter></function> in the example.";

#[tokio::test]
async fn bare_function_is_prose_in_unary_and_before_a_wrapped_call() {
    for suffix in [String::new(), call("NULL", "[]")] {
        let (text, calls) = parse_chat_tool_calls(
            format!("{EXAMPLE}{suffix}"),
            Some(PARSER),
            Some(&[write_stdin()]),
            true,
        )
        .await;
        assert_eq!(text, EXAMPLE);
        assert_eq!(
            calls.unwrap_or_default().len(),
            usize::from(!suffix.is_empty())
        );
    }
}

#[tokio::test]
async fn bare_function_is_prose_in_the_jail_even_when_split_or_unfinished() {
    for chunks in [
        vec![EXAMPLE],
        vec!["<", "f", "f <fff form <fini>"],
        vec![
            "Use <fu",
            "nction=write_stdin><parameter=chars>NULL",
            "</parameter></function> in the example.",
        ],
        vec!["Use <function=write_stdin><parameter=chars>NULL"],
    ] {
        let items = chunks
            .iter()
            .map(|text| stream_item(text, None))
            .chain([stream_done(Finish::Stop)])
            .collect::<Vec<_>>();
        let output = apply_tool_calling_jail(
            Some(PARSER.into()),
            Some(Choice::Auto),
            Some(vec![write_stdin()]),
            false,
            stream::iter(items),
            true,
        )
        .collect::<Vec<_>>()
        .await;
        if chunks.len() == 1 {
            // Even a never-closed example must arrive before the terminal frame.
            assert!(choice(&output[0]).finish_reason.is_none());
            assert_eq!(
                choice(&output[0]).delta.content,
                Some(ChatCompletionMessageContent::Text(chunks[0].into()))
            );
        }
        let mut text = String::new();
        for item in output {
            let delta = &choice(&item).delta;
            assert!(delta.tool_calls.is_none(), "{delta:?}");
            if let Some(ChatCompletionMessageContent::Text(s)) = &delta.content {
                text.push_str(s);
            }
        }
        assert_eq!(text, chunks.concat());
    }
}

async fn assert_fence_routes(chunks: &[&str], expected_text: &str, expected_chars: &[&str]) {
    let expected_calls: Vec<_> = expected_chars
        .iter()
        .map(|chars| json!({"chars": chars, "session_id": 7, "repositories": []}))
        .collect();
    let (text, calls) =
        parse_chat_tool_calls(chunks.concat(), Some(PARSER), Some(&[write_stdin()]), true).await;
    assert_eq!(text, expected_text, "unary prose");
    let calls: Vec<Value> = calls
        .unwrap_or_default()
        .into_iter()
        .map(|call| {
            assert_eq!(call.function.name, "write_stdin");
            serde_json::from_str(&call.function.arguments).unwrap()
        })
        .collect();
    assert_eq!(calls, expected_calls, "unary calls");

    for inline_finish in [false, true] {
        let mut items: Vec<_> = chunks
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let finish = (inline_finish && index + 1 == chunks.len()).then_some(Finish::Stop);
                stream_item(text, finish)
            })
            .collect();
        if !inline_finish {
            items.push(stream_done(Finish::Stop));
        }
        let mut output = apply_tool_calling_jail(
            Some(PARSER.into()),
            Some(Choice::Auto),
            Some(vec![write_stdin()]),
            false,
            stream::iter(items),
            true,
        )
        .boxed();
        let mut text = String::new();
        let mut calls = vec![];
        let mut ids = std::collections::HashSet::new();
        let mut finish = None;
        while let Some(item) = output.next().await {
            assert!(finish.is_none(), "content followed the finish frame");
            let choice = choice(&item);
            if let Some(ChatCompletionMessageContent::Text(delta)) = &choice.delta.content {
                text.push_str(delta);
            }
            if expected_calls.is_empty() {
                assert!(choice.delta.tool_calls.is_none(), "{:?}", choice.delta);
            }
            for call in choice.delta.tool_calls.iter().flatten() {
                assert_eq!(call.index as usize, calls.len());
                assert!(ids.insert(call.id.as_ref().unwrap().clone()));
                calls.push(arguments(call));
            }
            finish = choice.finish_reason;
        }
        assert_eq!(text, expected_text, "streaming prose");
        assert_eq!(calls, expected_calls, "streaming calls");
        let expected_finish = if expected_calls.is_empty() {
            Finish::Stop
        } else {
            Finish::ToolCalls
        };
        assert_eq!(finish, Some(expected_finish));
    }
}

#[tokio::test]
async fn fenced_example_survives_split_delimiters_and_contentless_finish() {
    let xml = call("λ &amp;", "[]");
    let tail = xml.strip_prefix("<tool_").unwrap();
    let split = ["Example:\n`", "``xml\n<tool_", tail, "\n``", "`"];
    let source = split.concat();
    let single_chars: Vec<_> = source
        .char_indices()
        .map(|(offset, ch)| &source[offset..offset + ch.len_utf8()])
        .collect();
    for chunks in [&[source.as_str()][..], &split, &single_chars] {
        assert_fence_routes(chunks, &source, &[]).await;
    }
}

#[tokio::test]
async fn real_calls_on_both_sides_of_a_fenced_example_preserve_the_example() {
    let before = call("before", "[]");
    let after = call("after", "[]");
    let example = format!(
        "\nExample:\n```xml\n{}\n```\nDone.\n",
        call("literal", "[]")
    );
    let source = format!("{before}{example}{after}");
    let single_chars: Vec<_> = source
        .char_indices()
        .map(|(offset, ch)| &source[offset..offset + ch.len_utf8()])
        .collect();
    for chunks in [
        &[&before[..], &example[..], &after[..]][..],
        &[&source[..]],
        &single_chars,
    ] {
        assert_fence_routes(chunks, &example, &["before", "after"]).await;
    }

    let third = call("last", "[]");
    let longer = format!("{before}{example}{after}{example}{third}");
    assert_fence_routes(&[&longer], &example.repeat(2), &["before", "after", "last"]).await;
}

#[tokio::test]
async fn fence_tracking_preserves_an_ordinary_partial_tool_opener_at_eof() {
    assert_fence_routes(&["Ordinary prose <to", "ol_"], "Ordinary prose <tool_", &[]).await;
}

#[tokio::test]
async fn line_start_inline_span_is_not_a_fence_before_a_real_call() {
    let prefix = "`example` ";
    let xml = call("inline", "[]");
    assert_fence_routes(&[prefix, &xml], prefix, &["inline"]).await;
}
