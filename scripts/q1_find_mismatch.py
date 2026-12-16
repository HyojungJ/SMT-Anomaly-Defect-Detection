"""Q1: 폴더 구분(NOR/DEF)과 bbox 라벨이 어긋나는 사진을 찾는다.

사용법 (프로젝트 루트에서 실행):
    python scripts/q1_find_mismatch.py                   # 목록 CSV만 만든다
    python scripts/q1_find_mismatch.py --render          # 박스를 그린 사진도 저장한다
    python scripts/q1_find_mismatch.py --render --limit 50   # 그룹마다 50장만 그린다

결과는 review/q1/ 에 저장된다.
    q1_list.csv   찾은 사진 목록. 마지막 열 '판정'에 직접 적으면 된다.
    <그룹>/       --render 를 켰을 때만 생긴다. 불량 박스는 빨강, 정상 박스는 초록.

그룹
    A_solder_nor_missing_part  납땜공정 정상 폴더인데 '불량_미삽' 박스가 있음
    B_solder_nor_other         납땜공정 정상 폴더인데 미삽 외 불량 박스가 있음
    C_pre_nor                  사전공정 정상 폴더인데 불량 박스가 있음
    D_def_no_defect_box        불량 폴더인데 불량 박스가 하나도 없음
    R1_ref_def_missing_part    (비교용) 불량 폴더의 '불량_미삽' 사진
    R2_ref_nor_normal_only     (비교용) 정상 폴더의 정상 박스만 있는 미삽 수집 사진
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "review" / "q1"


def load_boxes(label_path):
    """json 한 개에서 (카테고리 이름, [x, y, w, h]) 목록을 읽는다."""
    j = json.loads((DATA / label_path).read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in j["categories"]}
    return [(names[a["category_id"]], a["bbox"]) for a in j["annotations"]]


def find_groups(rows):
    """manifest 행들을 읽어 불일치 그룹과 비교용 그룹을 만든다."""
    info = {}
    for r in rows:
        boxes = load_boxes(r["label_path"])
        defects = sorted({n[len("불량_"):] for n, _ in boxes if n.startswith("불량_")})
        info[r["sample_id"]] = (r, boxes, defects)

    groups = defaultdict(list)
    for sid, (r, _, defects) in info.items():
        if r["collect_status"] == "NOR" and defects:
            if r["process"] == "pre":
                groups["C_pre_nor"].append(sid)
            elif "미삽" in defects:
                groups["A_solder_nor_missing_part"].append(sid)
            else:
                groups["B_solder_nor_other"].append(sid)
        elif r["collect_status"] == "DEF" and not defects:
            groups["D_def_no_defect_box"].append(sid)
    return info, groups


def add_reference_groups(info, groups, n, seed):
    """비교 기준이 되는 사진을 무작위로 뽑는다 (납땜공정, 미삽 수집 묶음)."""
    rng = random.Random(seed)
    ms = [s for s, (r, _, _) in info.items() if r["process"] == "solder" and r["collect_type"] == "미삽"]
    ref_def = [s for s in ms if info[s][0]["collect_status"] == "DEF" and "미삽" in info[s][2]]
    ref_nor = [s for s in ms if info[s][0]["collect_status"] == "NOR" and not info[s][2]]
    groups["R1_ref_def_missing_part"] = rng.sample(ref_def, min(n, len(ref_def)))
    groups["R2_ref_nor_normal_only"] = rng.sample(ref_nor, min(n, len(ref_nor)))


def load_font(size=16):
    from PIL import ImageFont

    for p in (r"C:\Windows\Fonts\malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render(image_path, boxes, out_path, font):
    """사진 위에 박스와 카테고리 이름을 그려 저장한다 (한글을 쓰려고 PIL 사용)."""
    from PIL import Image, ImageDraw

    im = Image.open(DATA / image_path).convert("RGB")
    d = ImageDraw.Draw(im)
    for name, (x, y, w, h) in boxes:
        color = (255, 40, 40) if name.startswith("불량_") else (0, 200, 0)
        d.rectangle([x, y, x + w, y + h], outline=color, width=3)
        tw = d.textlength(name, font=font)
        ty = max(0, y - 20)
        d.rectangle([x, ty, x + tw + 6, ty + 20], fill=color)
        d.text((x + 3, ty), name, fill=(255, 255, 255), font=font)
    im.save(out_path, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true", help="박스를 그린 사진도 저장한다")
    ap.add_argument("--limit", type=int, default=None, help="그룹마다 최대 몇 장까지 그릴지 (무작위, 기본: 전부)")
    ap.add_argument("--refs", type=int, default=12, help="비교용 사진 장수 (기본 12)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8-sig")))
    info, groups = find_groups(rows)
    add_reference_groups(info, groups, args.refs, args.seed)

    OUT.mkdir(parents=True, exist_ok=True)
    list_rows = []
    for gname, sids in groups.items():
        for sid in sorted(sids):
            r, boxes, defects = info[sid]
            list_rows.append({
                "group": gname,
                "sample_id": sid,
                "process": r["process"],
                "split": r["split"],
                "collect_status": r["collect_status"],
                "collect_type": r["collect_type"],
                "bbox_defect_types": ",".join(defects),
                "n_defect_boxes": sum(n.startswith("불량_") for n, _ in boxes),
                "n_normal_boxes": sum(n.startswith("정상_") for n, _ in boxes),
                "image_path": r["image_path"],
                "label_path": r["label_path"],
                "판정(맞음/오류/모름)": "",
            })
    with open(OUT / "q1_list.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(list_rows[0].keys()))
        w.writeheader()
        w.writerows(list_rows)

    mismatch = {g: v for g, v in groups.items() if not g.startswith("R")}
    print("불일치 사진:", sum(len(v) for v in mismatch.values()), "장")
    for g, v in groups.items():
        by_split = Counter(info[s][0]["split"] for s in v)
        print(f"  {g:28s} {len(v):5d}장  {dict(by_split)}")
    print("목록 저장:", OUT / "q1_list.csv")

    if args.render:
        font = load_font()
        rng = random.Random(args.seed)
        total = 0
        for gname, sids in groups.items():
            pick = sorted(sids)
            if args.limit is not None and len(pick) > args.limit:
                pick = sorted(rng.sample(pick, args.limit))
            gdir = OUT / gname
            gdir.mkdir(exist_ok=True)
            for sid in pick:
                r, boxes, _ = info[sid]
                render(r["image_path"], boxes, gdir / f"{sid}.jpg", font)
            total += len(pick)
        print("그린 사진:", total, "장 ->", OUT)


if __name__ == "__main__":
    main()
