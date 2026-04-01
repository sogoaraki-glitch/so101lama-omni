#!/usr/bin/env python3
import argparse, os, json, glob, subprocess, sys

def play(path: str):
    # ffplay → aplay の順にトライ
    for cmd in (["ffplay","-nodisp","-autoexit","-loglevel","quiet",path], ["aplay", path]):
        try:
            subprocess.run(cmd, check=True)
            return
        except FileNotFoundError:
            continue
    print("ffplay/aplay が見つかりません。", file=sys.stderr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="omni_speech/infer/examples")
    args = ap.parse_args()

    answer_json = os.path.join(args.root, "answer.json")
    wav_dir = os.path.join(args.root, "answer_wav")

    # JSONL からテキストを拾う（prediction 優先、他キーも一応対応）
    texts = []
    if os.path.exists(answer_json):
        with open(answer_json, "r") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                for k in ("prediction","text","response","answer","output_text"):
                    if k in o and o[k]:
                        texts.append(str(o[k]))
                        break

    wavs = sorted(glob.glob(os.path.join(wav_dir, "*.wav")))
    if not wavs:
        print("WAV が見つかりません:", wav_dir)
        sys.exit(1)

    # インデックスで対応付け（0_pred.wav ↔ 0行目…）
    for i, wav in enumerate(wavs):
        t = texts[i] if i < len(texts) else "(no text in answer.json)"
        print(f"\n[{i}] {t}")
        input("Press <Enter> to play…")
        play(wav)

if __name__ == "__main__":
    main()
