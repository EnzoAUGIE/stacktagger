"""Upload parsing and body-size limits (``stacktagger.api.uploads``), without any server."""

from __future__ import annotations

import asyncio
import json

import pytest

from stacktagger.api.uploads import (
    ALLOWED_CONTENT_TYPES,
    MULTIPART_OVERHEAD_BYTES,
    BodySizeLimitMiddleware,
    InvalidUploadError,
    PayloadTooLargeError,
    UnsupportedMediaTypeError,
    UploadLimits,
    check_batch_size,
    parse_titles_file,
)

LIMITS = UploadLimits(max_bytes=2_000, max_titles=5)
SECRET = "my very private question"


def _parse(filename, content, content_type=None, limits=LIMITS):
    data = content.encode("utf-8") if isinstance(content, str) else content
    return parse_titles_file(filename, content_type, data, limits)


# --- limits -------------------------------------------------------------------------------------


def test_max_body_bytes_adds_the_multipart_overhead():
    assert LIMITS.max_body_bytes == 2_000 + MULTIPART_OVERHEAD_BYTES


def test_check_batch_size_accepts_the_limit_and_refuses_one_more_with_413():
    check_batch_size(5, LIMITS)
    with pytest.raises(PayloadTooLargeError) as error:
        check_batch_size(6, LIMITS)
    assert error.value.status_code == 413
    assert "5" in error.value.detail


# --- TXT and CSV happy paths ----------------------------------------------------------------------


def test_txt_one_title_per_line_skips_blank_lines_and_strips():
    content = "  how to sort a list  \r\n\r\n\nwhat is a lambda\n"
    assert _parse("titles.txt", content) == ["how to sort a list", "what is a lambda"]


def test_csv_reads_the_title_column_whatever_its_case_position_and_padding():
    content = 'id, Title ,x\n1,how to sort,a\n\n2,"what is, a lambda",b\n'
    assert _parse("data.CSV", content) == ["how to sort", "what is, a lambda"]


def test_csv_tolerates_a_utf8_bom_and_quoted_multiline_titles():
    content = '\ufefftitle\n"a title\nacross lines"\nplain title\n'
    assert _parse("t.csv", content) == ["a title\nacross lines", "plain title"]


def test_csv_skips_leading_blank_lines_before_the_header():
    assert _parse("t.csv", "\n\ntitle\nsome title\n") == ["some title"]


def test_content_type_parameters_and_case_are_ignored():
    assert _parse("t.txt", "some title", "Text/Plain; charset=utf-8") == ["some title"]
    assert _parse("t.csv", "title\nsome title", "application/vnd.ms-excel") == ["some title"]


def test_a_missing_content_type_is_accepted():
    assert _parse("t.txt", "some title", None) == ["some title"]


def test_the_exact_limits_are_accepted():
    content = "\n".join(f"title {i}" for i in range(5))
    assert len(_parse("t.txt", content)) == 5
    padded = UploadLimits(max_bytes=len("some title"), max_titles=5)
    assert _parse("t.txt", "some title", limits=padded) == ["some title"]


# --- 415 ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("filename", ["titles.json", "titles.xlsx", "titles", "", None, ".csv.exe"])
def test_other_extensions_or_no_filename_are_415(filename):
    with pytest.raises(UnsupportedMediaTypeError) as error:
        _parse(filename, "some title")
    assert error.value.status_code == 415


@pytest.mark.parametrize("content_type", ["application/json", "image/png", "text/html"])
def test_a_content_type_outside_the_allow_list_is_415(content_type):
    with pytest.raises(UnsupportedMediaTypeError):
        _parse("t.txt", "some title", content_type)


def test_the_content_type_allow_list_is_what_the_contract_says():
    assert {"text/csv", "text/plain"} <= ALLOWED_CONTENT_TYPES


def test_the_extension_is_taken_from_the_basename_only():
    with pytest.raises(UnsupportedMediaTypeError):
        _parse("../data.csv/payload", "some title")
    assert _parse("C:\\users\\me\\titles.txt", "some title") == ["some title"]


# --- 413 ------------------------------------------------------------------------------------------


def test_a_file_over_max_bytes_is_413_before_any_parsing():
    with pytest.raises(PayloadTooLargeError, match="2000"):
        _parse("t.txt", b"\xff" * 2_001)  # not even decoded: the size check comes first


def test_more_than_max_titles_is_413_and_parsing_stops_there():
    content = "\n".join(f"title {i}" for i in range(6))
    with pytest.raises(PayloadTooLargeError) as error:
        _parse("t.txt", content)
    assert "5" in error.value.detail


def test_more_than_max_titles_wins_over_a_later_malformed_line():
    content = "\n".join(f"title {i}" for i in range(6)) + "\n\x00bad"
    # the NUL is caught by the decode step first: 422, before any title is counted
    with pytest.raises(InvalidUploadError):
        _parse("t.txt", content)
    content = "title\n" + "\n".join(f"title {i}" for i in range(6)) + '\n"unterminated'
    with pytest.raises(PayloadTooLargeError):
        _parse("t.csv", content)


def test_csv_blank_rows_do_not_count_as_titles():
    content = "title\n" + "\n,\n".join(f"title {i}" for i in range(5)) + "\n"
    assert len(_parse("t.csv", content)) == 5


# --- 422 ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("filename", ["t.txt", "t.csv"])
def test_an_empty_file_is_422(filename):
    with pytest.raises(InvalidUploadError, match="vide"):
        _parse(filename, b"")


@pytest.mark.parametrize("filename", ["t.txt", "t.csv"])
def test_a_file_without_any_title_is_422(filename):
    with pytest.raises(InvalidUploadError, match="Aucun titre"):
        _parse(filename, "\n  \n\n" if filename.endswith("txt") else "title\n\n \n")


def test_a_non_utf8_file_is_422():
    with pytest.raises(InvalidUploadError, match="UTF-8"):
        _parse("t.txt", "titre accentué".encode("latin-1"))


def test_a_nul_byte_is_422():
    with pytest.raises(InvalidUploadError, match="nul"):
        _parse("t.txt", b"some title\x00")


def test_a_csv_without_a_title_column_is_422():
    with pytest.raises(InvalidUploadError, match="title"):
        _parse("t.csv", "name,body\nfoo,bar\n")


def test_a_malformed_csv_is_422_with_the_line_number_and_no_content():
    huge = "x" * 200_000  # over the csv module field size limit
    limits = UploadLimits(max_bytes=1_000_000, max_titles=5)
    with pytest.raises(InvalidUploadError, match=r"ligne \d+") as error:
        _parse("t.csv", f'title\n"{huge}"\n', limits=limits)
    assert "xxx" not in error.value.detail


def test_titles_outside_3_to_300_characters_are_422_listing_line_numbers_only():
    limits = UploadLimits(max_bytes=10_000, max_titles=50)
    lines = ["valid title", "ab", SECRET, "x" * 301, "another fine one"]
    with pytest.raises(InvalidUploadError) as error:
        _parse("t.txt", "\n".join(lines), limits=limits)
    assert "2, 4" in error.value.detail
    assert SECRET not in error.value.detail


def test_at_most_ten_line_numbers_are_reported():
    limits = UploadLimits(max_bytes=10_000, max_titles=50)
    with pytest.raises(InvalidUploadError) as error:
        _parse("t.txt", "\n".join(["ab"] * 30), limits=limits)
    assert error.value.detail.count(",") == 9


def test_a_short_csv_row_counts_as_an_empty_title_with_its_line_number():
    with pytest.raises(InvalidUploadError, match="3"):
        _parse("t.csv", "id,title\n1,a fine title\n2\n")


# --- BodySizeLimitMiddleware ---------------------------------------------------------------------


class Recorder:
    """A fake ASGI app that reads the whole body, and a driver that records the exchange."""

    def __init__(self) -> None:
        self.reached = False
        self.body_bytes = 0

    async def app(self, scope, receive, send):
        self.reached = True
        more = True
        while more:
            message = await receive()
            self.body_bytes += len(message.get("body", b""))
            more = message.get("more_body", False)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


def _drive(middleware, *, method="POST", path="/predict/file", headers=(), chunks=(b"",)):
    sent: list[dict] = []
    consumed = {"chunks": 0}
    queue = list(chunks)

    async def receive():
        consumed["chunks"] += 1
        body = queue.pop(0) if queue else b""
        return {"type": "http.request", "body": body, "more_body": bool(queue)}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": method, "path": path, "headers": list(headers)}
    asyncio.run(middleware(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, body, consumed["chunks"]


def _middleware(recorder, limit=100):
    return BodySizeLimitMiddleware(
        recorder.app, paths=frozenset({"/predict/file"}), max_body_bytes=lambda: limit
    )


def test_a_declared_content_length_over_the_limit_is_413_and_nothing_is_read():
    recorder = Recorder()
    status, body, chunks_read = _drive(
        _middleware(recorder), headers=[(b"content-length", b"101")], chunks=[b"x" * 101]
    )
    assert status == 413
    assert "volumineux" in json.loads(body)["detail"]
    assert not recorder.reached and chunks_read == 0


def test_a_lying_or_missing_content_length_is_caught_while_streaming():
    recorder = Recorder()
    chunks = [b"x" * 40] * 50  # 2000 bytes, limit 100
    status, _, chunks_read = _drive(
        _middleware(recorder), headers=[(b"content-length", b"10")], chunks=chunks
    )
    assert status == 413
    assert chunks_read == 3  # cut at the first chunk crossing the limit, not 50
    assert recorder.body_bytes == 80


def test_a_body_within_the_limit_passes_through():
    recorder = Recorder()
    status, body, _ = _drive(
        _middleware(recorder),
        headers=[(b"content-length", b"100")],
        chunks=[b"x" * 50, b"y" * 50],
    )
    assert (status, body) == (200, b"ok")
    assert recorder.body_bytes == 100


@pytest.mark.parametrize(
    ("method", "path"), [("GET", "/predict/file"), ("POST", "/predict"), ("POST", "/health")]
)
def test_other_methods_and_paths_are_not_limited(method, path):
    recorder = Recorder()
    status, _, _ = _drive(_middleware(recorder), method=method, path=path, chunks=[b"x" * 500])
    assert status == 200 and recorder.body_bytes == 500


def test_non_http_scopes_are_passed_through():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["type"])

    middleware = BodySizeLimitMiddleware(app, paths=frozenset(), max_body_bytes=lambda: 1)
    asyncio.run(middleware({"type": "lifespan"}, None, None))
    assert seen == ["lifespan"]


def test_the_limit_is_read_at_each_request():
    recorder = Recorder()
    limit = {"value": 10}
    middleware = BodySizeLimitMiddleware(
        recorder.app, paths=frozenset({"/predict/file"}), max_body_bytes=lambda: limit["value"]
    )
    assert _drive(middleware, chunks=[b"x" * 50])[0] == 413
    limit["value"] = 100
    assert _drive(middleware, chunks=[b"x" * 50])[0] == 200


def test_a_413_is_never_sent_once_the_app_has_started_its_response():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        while (await receive())["type"] != "http.disconnect":
            pass
        await send({"type": "http.response.body", "body": b"partial"})

    middleware = BodySizeLimitMiddleware(
        app, paths=frozenset({"/predict/file"}), max_body_bytes=lambda: 10
    )
    status, body, _ = _drive(middleware, chunks=[b"x" * 8, b"y" * 8])
    assert (status, body) == (200, b"partial")


def test_an_app_error_after_our_413_is_swallowed_but_other_errors_propagate():
    async def failing(scope, receive, send):
        await receive()
        raise RuntimeError("client went away")

    middleware = BodySizeLimitMiddleware(
        failing, paths=frozenset({"/predict/file"}), max_body_bytes=lambda: 10
    )
    assert _drive(middleware, chunks=[b"x" * 20])[0] == 413
    with pytest.raises(RuntimeError, match="client went away"):
        _drive(middleware, chunks=[b"x" * 5])
