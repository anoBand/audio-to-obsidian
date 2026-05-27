"""
audio_to_obsidian.py (faster-whisper + Gemini CLI 버전)
────────────────────────────────────────────────
1. Lectures/1_Audio/ 의 녹음 파일을 faster-whisper로 로컬 STT
2. Lectures/2_RawText/ 에 txt 저장
3. Gemini CLI로 GEMINI.md 프롬프트 기반 마크다운 노트 생성
4. Lectures/3_Notes/ 에 .md 파일 저장
"""

import argparse
import os
import re
import subprocess
import traceback
from pathlib import Path
from faster_whisper import WhisperModel

# ── 1. 경로 설정 ──────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
VAULT_ROOT = SCRIPT_DIR.parent

AUDIO_DIR = VAULT_ROOT / "Lectures" / "1_Audio"
TXT_DIR   = VAULT_ROOT / "Lectures" / "2_RawText"
NOTES_DIR = VAULT_ROOT / "Lectures" / "3_Notes"
GEMINI_MD = SCRIPT_DIR / "GEMINI.md"

AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".ogg"}

# ── 2. Whisper 설정 (4070Ti Super 기준 최적) ──────────────────────
WHISPER_MODEL    = "large-v3"
WHISPER_DEVICE   = "cuda"
WHISPER_COMPUTE  = "float16"  # VRAM 절약하면서 속도 유지

# ── 3. 유틸리티 ───────────────────────────────────────────────────
def safe_stem(filename: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "", Path(filename).stem).strip()

def already_processed(audio_file: Path) -> bool:
    expected_name = f"{safe_stem(audio_file.name)}.md"
    return any(NOTES_DIR.rglob(expected_name))

# ── 4. STT (faster-whisper 로컬) ──────────────────────────────────
def process_stt(audio_path: Path):
    stem    = safe_stem(audio_path.name)
    txt_file = TXT_DIR / f"{stem}.txt"

    if txt_file.exists():
        print(f"  [1/2] STT 이미 존재, 건너뜀: {txt_file.name}")
        return

    print(f"  [1/2] Whisper STT 시작: {audio_path.name}")
    print(f"        모델 로딩 중 (첫 실행 시 다운로드, 약 3GB)...")

    model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)

    segments, info = model.transcribe(
        str(audio_path),
        language="ko",
        beam_size=5,
        vad_filter=True,          # 침묵 구간 자동 제거
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    print(f"        감지 언어: {info.language} / 전체 길이: {info.duration:.0f}초")
    print(f"        텍스트 추출 중", end="", flush=True)

    TXT_DIR.mkdir(parents=True, exist_ok=True)
    with open(txt_file, "w", encoding="utf-8") as f:
        for segment in segments:
            f.write(segment.text.strip() + "\n")
            print(".", end="", flush=True)

    print(f"\n        ✨ STT 완료: {txt_file.name}")

# ── 5. 노트 생성 (Gemini CLI) ─────────────────────────────────────
def generate_obsidian_note(stem: str):
    print(f"  [2/2] Gemini CLI로 노트 생성 중...")

    txt_file = TXT_DIR / f"{stem}.txt"
    out_md   = NOTES_DIR / f"{stem}.md"

    if not txt_file.exists():
        raise FileNotFoundError(f"STT 파일 없음: {txt_file}")
    if not GEMINI_MD.exists():
        raise FileNotFoundError(f"GEMINI.md 없음: {GEMINI_MD}")

    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    prompt = (
        f"{GEMINI_MD.read_text(encoding='utf-8')}\n\n"
        f"[지시사항]: 아래 STT 텍스트를 위 지침에 맞춰 완벽한 Obsidian 마크다운 노트로 정리하라.\n\n"
        f"{txt_file.read_text(encoding='utf-8')}"
    )

    # 프롬프트를 임시 파일로 저장 후 CLI에 파이프
    tmp_prompt = SCRIPT_DIR / "_tmp_prompt.txt"
    tmp_prompt.write_text(prompt, encoding="utf-8")

    # ✨ 수정된 코드 (윈도우 글자 수 제한 우회 및 npm 경로 에러 방지)
    try:
        # 1. npm으로 전역 설치된 패키지는 윈도우에서 .cmd 확장자가 붙습니다.
        cli_command = "gemini.cmd" if os.name == 'nt' else "gemini"
        
        # 2. 긴 텍스트를 인자(-p)로 직접 넣지 않고, 임시 파일을 열어 파이프(stdin)로 안전하게 밀어 넣습니다.
        with open(tmp_prompt, "r", encoding="utf-8") as f:
            result = subprocess.run(
                [cli_command], # 또는 CLI 스펙에 따라 [cli_command, "generate"] 등으로 수정
                stdin=f,       # 임시 파일 내용을 안전하게 주입
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=600,  
            )

        if result.returncode != 0:
            raise RuntimeError(f"Gemini CLI 오류:\n{result.stderr}")

        out_md.write_text(result.stdout, encoding="utf-8")
        print(f"  ✨ [완료] 노트 저장됨: {out_md}")

    finally:
        if tmp_prompt.exists():
            tmp_prompt.unlink()

# ── 6. 메인 ───────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file",  help="특정 파일만 처리")
    parser.add_argument("--force", action="store_true", help="이미 처리된 파일도 재처리")
    parser.add_argument("--stt-only",  action="store_true", help="STT만 실행")
    parser.add_argument("--note-only", action="store_true", help="노트 생성만 실행 (STT 건너뜀)")
    args = parser.parse_args()

    if args.file:
        audio_files = [AUDIO_DIR / args.file]
        if not audio_files[0].exists():
            print(f"[오류] 파일 없음: {audio_files[0]}")
            raise SystemExit(1)
    else:
        audio_files = sorted(
            f for f in AUDIO_DIR.iterdir()
            if f.suffix.lower() in AUDIO_EXTENSIONS
        )

    if not args.force:
        audio_files = [f for f in audio_files if not already_processed(f)]

    if not audio_files:
        print("\n✅ 처리할 파일이 없습니다.")
        raise SystemExit(0)

    print(f"\n🚀 총 {len(audio_files)}개 강의 처리 시작...")

    for audio_path in audio_files:
        print(f"\n{'='*60}")
        print(f"🎯 타겟: {audio_path.name}")
        try:
            if not args.note_only:
                process_stt(audio_path)
            if not args.stt_only:
                generate_obsidian_note(safe_stem(audio_path.name))
        except Exception:
            print(f"\n🚨 오류 발생: {audio_path.name}")
            traceback.print_exc()

if __name__ == "__main__":
    main()