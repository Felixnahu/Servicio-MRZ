from servicio_mrz import trace


def test_trace_records_events_counters_and_persists(tmp_path):
    trace.configure(tmp_path / "trazas.jsonl")
    token = trace.start("0001")
    trace.count("rec_linea", 3)
    trace.add("foto", ancho=100, alto=50)
    with trace.span("paso") as step:
        step["ok"] = True
    record = trace.finish(token, fotos=2)
    assert record["contadores"] == {"rec_linea": 3}
    assert [e["e"] for e in record["eventos"]] == ["foto", "paso"]
    assert record["eventos"][1]["ok"] is True and "ms" in record["eventos"][1]
    saved = trace.last(5)
    assert len(saved) == 1 and saved[0]["rid"] == "0001" and saved[0]["fotos"] == 2
    trace.configure(None)


def test_trace_outside_a_request_is_a_noop():
    trace.add("nada")
    trace.count("nada")
    with trace.span("nada"):
        pass
    assert trace.current() is None
