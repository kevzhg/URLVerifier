from __future__ import annotations

import csv
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Callable, cast
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import pandas as pd
import streamlit as st

try:
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError
except ImportError:  # pragma: no cover - handled in app UI
    YoutubeDL = None
    DownloadError = Exception


URL_PATTERN = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
TRAILING_PUNCTUATION = ").,;:!?]}>\"'"

STATUS_ACTIVE = "active"
STATUS_DELETED = "deleted_or_not_found"
STATUS_PRIVATE = "private_or_login_required"
STATUS_RATE_LIMITED = "rate_limited_or_blocked"
STATUS_FAILED = "check_failed"

STATUS_ORDER = [
    STATUS_ACTIVE,
    STATUS_DELETED,
    STATUS_PRIVATE,
    STATUS_RATE_LIMITED,
    STATUS_FAILED,
]


def clean_candidate_url(raw_match: str) -> str:
    candidate = str(raw_match or "").strip()
    while candidate and candidate[-1] in TRAILING_PUNCTUATION:
        candidate = candidate[:-1]
    return candidate


def decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def get_platform(url: str) -> str | None:
    netloc = urlparse(url).netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if netloc.startswith("m."):
        netloc = netloc[2:]

    if "instagram.com" in netloc:
        return "instagram"
    if "tiktok.com" in netloc:
        return "tiktok"
    if "youtube.com" in netloc or "youtu.be" in netloc:
        return "youtube"
    return None


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if netloc.startswith("m.") and "youtube.com" in netloc:
        netloc = netloc[2:]

    path = re.sub(r"/+", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    query = ""
    if "youtube.com" in netloc and path == "/watch":
        params = parse_qs(parsed.query)
        video_id = (params.get("v") or [""])[0]
        if video_id:
            query = urlencode({"v": video_id})
    normalized = urlunparse(("https", netloc, path, "", query, ""))
    return normalized


def infer_url_kind(url: str, platform: str) -> str:
    parsed = urlparse(url)
    path = (parsed.path or "").lower()
    query = parsed.query.lower()

    if platform == "instagram":
        if "/reel/" in path:
            return "reel"
        if "/p/" in path:
            return "post"
        if "/tv/" in path:
            return "tv"
        if "/stories/" in path:
            return "story"
        return "unknown"

    if platform == "tiktok":
        if "/video/" in path:
            return "video"
        if path.startswith("/t/"):
            return "short_link"
        return "unknown"

    if platform == "youtube":
        if "youtu.be" in parsed.netloc.lower():
            return "short_link"
        if "/shorts/" in path:
            return "short"
        if path == "/watch" and "v=" in query:
            return "video"
        if "/live/" in path:
            return "live"
        return "unknown"

    return "unknown"


def extract_urls_from_text(
    text: str,
    source_type: str,
    source_name: str,
    start_index: int,
) -> tuple[list[dict], int, int]:
    occurrences: list[dict] = []
    detection_index = start_index
    total_detected = 0

    for line_number, line in enumerate(str(text or "").splitlines(), start=1):
        for match in URL_PATTERN.finditer(line):
            raw_url = match.group(0)
            total_detected += 1

            resolved_url = clean_candidate_url(raw_url)
            if not resolved_url:
                continue

            platform = get_platform(resolved_url)
            if not platform:
                continue

            normalized_url = normalize_url(resolved_url)
            occurrences.append(
                {
                    "detection_index": detection_index,
                    "source_type": source_type,
                    "source_name": source_name,
                    "source_location": f"line {line_number}",
                    "original_url": raw_url,
                    "resolved_url": resolved_url,
                    "normalized_url": normalized_url,
                    "platform": platform,
                    "url_kind": infer_url_kind(resolved_url, platform),
                }
            )
            detection_index += 1

    return occurrences, detection_index, total_detected


def extract_urls_from_csv_text(
    csv_text: str,
    source_name: str,
    start_index: int,
) -> tuple[list[dict], int, int]:
    occurrences: list[dict] = []
    detection_index = start_index
    total_detected = 0

    if not csv_text.strip():
        return occurrences, detection_index, total_detected

    sample = "\n".join(csv_text.splitlines()[:20])
    has_header = True
    try:
        has_header = csv.Sniffer().has_header(sample)
    except csv.Error:
        has_header = True

    reader = csv.reader(io.StringIO(csv_text))
    headers: list[str] = []
    data_start_row = 1

    if has_header:
        headers = next(reader, [])
        data_start_row = 2

    for row_number, row in enumerate(reader, start=data_start_row):
        for col_index, value in enumerate(row):
            column_name = (
                headers[col_index].strip()
                if col_index < len(headers) and str(headers[col_index]).strip()
                else f"column_{col_index + 1}"
            )
            cell_text = str(value or "")
            for match in URL_PATTERN.finditer(cell_text):
                raw_url = match.group(0)
                total_detected += 1

                resolved_url = clean_candidate_url(raw_url)
                if not resolved_url:
                    continue

                platform = get_platform(resolved_url)
                if not platform:
                    continue

                normalized_url = normalize_url(resolved_url)
                occurrences.append(
                    {
                        "detection_index": detection_index,
                        "source_type": "file",
                        "source_name": source_name,
                        "source_location": f"row {row_number}, column {column_name}",
                        "original_url": raw_url,
                        "resolved_url": resolved_url,
                        "normalized_url": normalized_url,
                        "platform": platform,
                        "url_kind": infer_url_kind(resolved_url, platform),
                    }
                )
                detection_index += 1

    return occurrences, detection_index, total_detected


def extract_occurrences(pasted_text: str, uploaded_file) -> tuple[list[dict], dict]:
    all_occurrences: list[dict] = []
    detection_index = 1
    total_detected = 0

    if pasted_text and pasted_text.strip():
        from_text, detection_index, count_detected = extract_urls_from_text(
            pasted_text,
            source_type="pasted_text",
            source_name="pasted_text",
            start_index=detection_index,
        )
        all_occurrences.extend(from_text)
        total_detected += count_detected

    if uploaded_file is not None:
        file_name = str(uploaded_file.name or "uploaded_file")
        file_ext = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""
        payload = uploaded_file.getvalue()

        if file_ext in {"txt", "md"}:
            file_text = decode_bytes(payload)
            from_file, detection_index, count_detected = extract_urls_from_text(
                file_text,
                source_type="file",
                source_name=file_name,
                start_index=detection_index,
            )
        elif file_ext == "csv":
            file_text = decode_bytes(payload)
            from_file, detection_index, count_detected = extract_urls_from_csv_text(
                file_text,
                source_name=file_name,
                start_index=detection_index,
            )
        else:
            from_file, count_detected = [], 0

        all_occurrences.extend(from_file)
        total_detected += count_detected

    stats = {
        "total_detected": total_detected,
        "supported_detected": len(all_occurrences),
        "skipped_unsupported": max(total_detected - len(all_occurrences), 0),
    }
    return all_occurrences, stats


def classify_error(message: str) -> str:
    lowered = str(message or "").lower()

    private_patterns = [
        "private",
        "login",
        "log in",
        "sign in",
        "permission",
        "followers only",
        "members-only",
        "authentication",
    ]
    if any(token in lowered for token in private_patterns):
        return STATUS_PRIVATE

    deleted_patterns = [
        "not found",
        "404",
        "does not exist",
        "has been removed",
        "no longer available",
        "video unavailable",
        "post unavailable",
        "this video is unavailable",
        "content isn't available",
        "unable to extract",
    ]
    if any(token in lowered for token in deleted_patterns):
        return STATUS_DELETED

    blocked_patterns = [
        "429",
        "too many requests",
        "rate limit",
        "try again later",
        "temporarily blocked",
        "captcha",
        "forbidden",
        "service unavailable",
    ]
    if any(token in lowered for token in blocked_patterns):
        return STATUS_RATE_LIMITED

    return STATUS_FAILED


def is_retryable_message(message: str) -> bool:
    lowered = str(message or "").lower()
    retryable_patterns = [
        "429",
        "too many requests",
        "try again later",
        "temporarily",
        "timed out",
        "timeout",
        "connection reset",
        "network is unreachable",
        "service unavailable",
        "http error 5",
    ]
    return any(token in lowered for token in retryable_patterns)


def verify_single_url(url: str, timeout_seconds: int) -> tuple[str, str]:
    if YoutubeDL is None:
        return STATUS_FAILED, "yt-dlp is not installed"

    options: dict[str, object] = {
        "quiet": True,
        "skip_download": True,
        "noplaylist": True,
        "no_warnings": True,
        "socket_timeout": int(timeout_seconds),
    }
    with YoutubeDL(cast(dict[str, Any], options)) as ydl:  # type: ignore[arg-type]
        info = ydl.extract_info(url, download=False)

    title = ""
    if isinstance(info, dict):
        title = str(info.get("title") or "").strip()
    if title:
        return STATUS_ACTIVE, f"metadata fetched: {title[:180]}"
    return STATUS_ACTIVE, "metadata fetched"


def verify_with_retry(
    url: str,
    retries: int,
    timeout_seconds: int,
    base_backoff_seconds: float,
) -> dict:
    attempt_count = max(1, retries + 1)
    last_status = STATUS_FAILED
    last_detail = ""

    for attempt in range(attempt_count):
        try:
            status, detail = verify_single_url(url, timeout_seconds)
            checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            return {
                "status": status,
                "status_detail": detail,
                "checked_at_utc": checked_at,
            }
        except DownloadError as exc:
            detail = str(exc)
            status = classify_error(detail)
            last_status = status
            last_detail = detail

            should_retry = (
                attempt < attempt_count - 1
                and (status == STATUS_RATE_LIMITED or is_retryable_message(detail))
            )
            if should_retry:
                time.sleep(base_backoff_seconds * (2**attempt))
                continue
            break
        except Exception as exc:  # pragma: no cover - defensive runtime handling
            detail = str(exc)
            status = STATUS_FAILED
            last_status = status
            last_detail = detail

            if attempt < attempt_count - 1 and is_retryable_message(detail):
                time.sleep(base_backoff_seconds * (2**attempt))
                continue
            break

    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    clean_detail = re.sub(r"\s+", " ", str(last_detail)).strip()[:300]
    return {
        "status": last_status,
        "status_detail": clean_detail or "no detail returned",
        "checked_at_utc": checked_at,
    }


def verify_unique_urls(
    normalized_urls: list[str],
    retries: int,
    timeout_seconds: int,
    max_workers: int,
    base_backoff_seconds: float,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, dict]:
    if not normalized_urls:
        return {}

    results: dict[str, dict] = {}
    total = len(normalized_urls)
    completed = 0

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
        future_map = {
            executor.submit(
                verify_with_retry,
                url,
                retries,
                timeout_seconds,
                base_backoff_seconds,
            ): url
            for url in normalized_urls
        }

        for future in as_completed(future_map):
            url = future_map[future]
            try:
                results[url] = future.result()
            except Exception as exc:  # pragma: no cover - defensive runtime handling
                results[url] = {
                    "status": STATUS_FAILED,
                    "status_detail": str(exc)[:300],
                    "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            completed += 1
            if progress_callback:
                progress_callback(completed, total)

    return results


def build_dataframes(occurrences: list[dict], check_results: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    unique_map: dict[str, dict] = {}

    for occurrence in occurrences:
        normalized_url = occurrence["normalized_url"]
        check = check_results.get(
            normalized_url,
            {
                "status": STATUS_FAILED,
                "status_detail": "not checked",
                "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        )

        row = {
            **occurrence,
            "status": check.get("status", STATUS_FAILED),
            "status_detail": check.get("status_detail", ""),
            "checked_at_utc": check.get("checked_at_utc", ""),
        }
        rows.append(row)

        unique_row = unique_map.get(normalized_url)
        if unique_row is None:
            unique_map[normalized_url] = {
                "first_detection_index": occurrence["detection_index"],
                "normalized_url": normalized_url,
                "first_original_url": occurrence["original_url"],
                "first_resolved_url": occurrence["resolved_url"],
                "platform": occurrence["platform"],
                "url_kind": occurrence["url_kind"],
                "status": check.get("status", STATUS_FAILED),
                "status_detail": check.get("status_detail", ""),
                "checked_at_utc": check.get("checked_at_utc", ""),
                "occurrence_count": 1,
                "detection_indexes": [occurrence["detection_index"]],
            }
        else:
            unique_row["occurrence_count"] += 1
            unique_row["detection_indexes"].append(occurrence["detection_index"])

    df_occurrences = pd.DataFrame(rows)
    if not df_occurrences.empty:
        df_occurrences = df_occurrences.sort_values("detection_index").reset_index(drop=True)

    unique_rows = list(unique_map.values())
    for item in unique_rows:
        item["detection_indexes"] = ", ".join(str(i) for i in item["detection_indexes"])
    df_unique = pd.DataFrame(unique_rows)
    if not df_unique.empty:
        df_unique = df_unique.sort_values("first_detection_index").reset_index(drop=True)

    return df_occurrences, df_unique


def status_count(df: pd.DataFrame, status: str) -> int:
    if df.empty:
        return 0
    return int((df["status"] == status).sum())


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def render_results(df_occurrences: pd.DataFrame, df_unique: pd.DataFrame, extraction_stats: dict) -> None:
    st.subheader("Summary")
    total_rows = int(df_occurrences.shape[0])
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Detected (supported)", total_rows)
    col2.metric("Active", status_count(df_occurrences, STATUS_ACTIVE))
    col3.metric("Deleted/Not Found", status_count(df_occurrences, STATUS_DELETED))
    col4.metric("Private/Login", status_count(df_occurrences, STATUS_PRIVATE))
    col5.metric("Rate Limited", status_count(df_occurrences, STATUS_RATE_LIMITED))
    col6.metric("Check Failed", status_count(df_occurrences, STATUS_FAILED))

    skipped = int(extraction_stats.get("skipped_unsupported", 0))
    if skipped > 0:
        st.info(
            f"Skipped {skipped} unsupported URLs (only Instagram, TikTok, and YouTube are checked)."
        )

    st.subheader("Filters")
    platform_options = ["all"] + sorted(df_occurrences["platform"].dropna().unique().tolist())
    status_options = ["all"] + STATUS_ORDER
    source_options = ["all"] + sorted(df_occurrences["source_name"].dropna().unique().tolist())

    filt1, filt2, filt3, filt4 = st.columns(4)
    selected_platform = filt1.selectbox("Platform", platform_options, index=0)
    selected_status = filt2.selectbox("Status", status_options, index=0)
    selected_source = filt3.selectbox("Source", source_options, index=0)
    show_broken_only = filt4.checkbox("Show broken only", value=False)

    filtered = df_occurrences.copy()
    if selected_platform != "all":
        filtered = filtered[filtered["platform"] == selected_platform]
    if selected_status != "all":
        filtered = filtered[filtered["status"] == selected_status]
    if selected_source != "all":
        filtered = filtered[filtered["source_name"] == selected_source]
    if show_broken_only:
        filtered = filtered[filtered["status"] != STATUS_ACTIVE]
    filtered = pd.DataFrame(filtered).sort_values("detection_index").reset_index(drop=True)

    st.subheader("Occurrences (in detected order)")
    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
        column_config={
            "resolved_url": st.column_config.LinkColumn("resolved_url"),
            "normalized_url": st.column_config.LinkColumn("normalized_url"),
        },
    )

    st.subheader("Unique URLs (deduped, by first detection order)")
    st.dataframe(
        df_unique,
        use_container_width=True,
        hide_index=True,
        column_config={
            "first_resolved_url": st.column_config.LinkColumn("first_resolved_url"),
            "normalized_url": st.column_config.LinkColumn("normalized_url"),
        },
    )

    broken_df = pd.DataFrame(df_occurrences[df_occurrences["status"] != STATUS_ACTIVE]).copy()
    broken_df = broken_df.sort_values("detection_index").reset_index(drop=True)

    st.subheader("Downloads")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download occurrences CSV",
        data=dataframe_to_csv_bytes(df_occurrences),
        file_name=f"url_occurrences_{timestamp}.csv",
        mime="text/csv",
    )
    d2.download_button(
        "Download unique URLs CSV",
        data=dataframe_to_csv_bytes(df_unique),
        file_name=f"url_unique_{timestamp}.csv",
        mime="text/csv",
    )
    d3.download_button(
        "Download broken-only CSV",
        data=dataframe_to_csv_bytes(broken_df),
        file_name=f"url_broken_{timestamp}.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="URL Availability Verifier", page_icon="🔎", layout="wide")
    st.title("Instagram / TikTok / YouTube URL Verifier")
    st.caption(
        "Paste text or upload a file, then verify whether each URL is still available."
    )

    if YoutubeDL is None:
        st.error("Missing dependency: yt-dlp. Install it with `pip install yt-dlp`.")
        st.stop()

    pasted_text = st.text_area(
        "Paste text block",
        height=220,
        placeholder="Paste any text containing Instagram, TikTok, or YouTube URLs...",
    )

    uploaded_file = st.file_uploader(
        "Drop in a file (.txt, .md, .csv)",
        type=["txt", "md", "csv"],
        accept_multiple_files=False,
    )

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    max_workers = ctrl1.slider("Concurrent checks", min_value=1, max_value=10, value=5)
    retries = ctrl2.slider("Retries", min_value=0, max_value=3, value=1)
    timeout_seconds = ctrl3.slider("Timeout per URL (seconds)", min_value=5, max_value=60, value=20)
    base_backoff = ctrl4.slider("Base backoff (seconds)", min_value=0.5, max_value=5.0, value=1.0)

    run_check = st.button("Verify URLs", type="primary")

    if run_check:
        occurrences, extraction_stats = extract_occurrences(pasted_text, uploaded_file)
        if not occurrences:
            st.warning("No supported URLs found. Add Instagram, TikTok, or YouTube links and try again.")
            st.session_state.pop("url_verifier_occurrences", None)
            st.session_state.pop("url_verifier_unique", None)
            st.session_state.pop("url_verifier_extraction_stats", None)
        else:
            unique_urls = list(dict.fromkeys(item["normalized_url"] for item in occurrences))
            progress_bar = st.progress(0.0)
            status_box = st.empty()

            def on_progress(done: int, total: int) -> None:
                if total <= 0:
                    return
                progress_bar.progress(done / total)
                status_box.caption(f"Checked {done}/{total} unique URLs")

            check_results = verify_unique_urls(
                normalized_urls=unique_urls,
                retries=retries,
                timeout_seconds=timeout_seconds,
                max_workers=max_workers,
                base_backoff_seconds=base_backoff,
                progress_callback=on_progress,
            )

            progress_bar.empty()
            status_box.empty()

            df_occurrences, df_unique = build_dataframes(occurrences, check_results)
            st.session_state["url_verifier_occurrences"] = df_occurrences
            st.session_state["url_verifier_unique"] = df_unique
            st.session_state["url_verifier_extraction_stats"] = extraction_stats

    df_occurrences = st.session_state.get("url_verifier_occurrences")
    df_unique = st.session_state.get("url_verifier_unique")
    extraction_stats = st.session_state.get("url_verifier_extraction_stats", {})

    if isinstance(df_occurrences, pd.DataFrame) and isinstance(df_unique, pd.DataFrame):
        render_results(df_occurrences, df_unique, extraction_stats)


if __name__ == "__main__":
    main()
