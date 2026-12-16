"""Q9: 실제 크기가 json과 다른 이미지(512x507)의 bbox가 어느 크기 기준으로 그려졌는지 확인한다.

배경
    json에는 모든 이미지가 512x512로 적혀 있지만, 실제로는 89장이 512x507(세로 5픽셀 짧음)이다.
    세로 5픽셀이 사라진 이유에 따라 YOLO 라벨을 만드는 방법이 달라진다.

    가설 H1  아래쪽 5줄이 잘렸다   → bbox 좌표는 그대로 맞다. 실제 크기(507)로 나누고 경계를 자른다
    가설 H2  위쪽 5줄이 잘렸다     → bbox의 y를 5만큼 빼야 맞는다
    가설 H3  세로로 줄여졌다(축소) → json 크기(512)로 나누면 맞는다

    어느 가설이든 차이는 최대 5픽셀(이미지 높이의 약 1%)이다.

확인 방법
    1) 좌표 검사: 이 사진들의 bbox 아래쪽 끝(y+h)이 507을 넘는지 본다.
       넘는 박스가 있으면 bbox가 512 기준으로 그려졌다는 뜻이다 (H1~H3 모두 가능, 507 기준은 아님).
    2) 이웃 사진 비교 (--match): 몇 초 간격으로 같은 기판을 찍은 512x512 사진과 OpenCV로 겹쳐 본다.
       - 507 사진을 512 사진 안에서 위아래로 밀어 가며 가장 잘 맞는 위치를 찾는다 (matchTemplate).
         위치 0이면 H1(아래가 잘림), 위치 5면 H2(위가 잘림)
       - 507 사진을 512로 늘려서 겹쳐 본다. 이쪽이 더 잘 맞으면 H3(축소)
       이웃 사진은 다른 순간에 찍은 것이라 기판이 조금 움직였을 수 있다. 유사도가 0.9 이상인 경우만 근거로 쓴다.
    3) 사진으로 보기 (--render): H1, H2, H3 각각의 방식으로 박스를 그려 나란히 저장한다.

사용법 (프로젝트 루트에서 실행):
    python scripts/q9_check_bbox_size.py                       # 1) 좌표 검사만
    python scripts/q9_check_bbox_size.py --match               # 2) 이웃 사진 비교도
    python scripts/q9_check_bbox_size.py --match --render 20   # 3) 20장을 가설별로 그려서 저장

결과는 review/q9/ 에 저장된다.
    q9_list.csv        크기가 다른 사진 목록과 사진별 검사 결과
    render/            --render 를 켰을 때만 생긴다
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "review" / "q9"
SIM_OK = 0.9  # 이웃 비교 결과를 근거로 인정할 최소 유사도


def read_rows():
    return list(csv.DictReader(open(DATA / "manifest.csv", encoding="utf-8-sig")))


def image_size(path):
    from PIL import Image

    with Image.open(path) as im:
        return im.size  # (width, height)


def load_label(path):
    j = json.loads(path.read_text(encoding="utf-8"))
    im = j["images"][0]
    names = {c["id"]: c["name"] for c in j["categories"]}
    boxes = [(names[a["category_id"]], a["bbox"]) for a in j["annotations"]]
    return (im["width"], im["height"]), boxes


def shot_time(sample_id):
    """파일 이름의 촬영 일시. 예: SD_NOR_CC_A_20250807-102831_00002 -> datetime"""
    return datetime.strptime(sample_id.split("_")[4], "%Y%m%d-%H%M%S")


def group_key(r):
    return (r["process"], r["split"], r["collect_status"], r["collect_type"])


def build_pool(rows):
    """이웃 후보를 수집 묶음별로 (촬영 시각, 행) 목록으로 묶어 둔다."""
    pool = {}
    for r in rows:
        pool.setdefault(group_key(r), []).append((shot_time(r["sample_id"]), r))
    return pool


def find_neighbor(row, pool):
    """같은 공정·분할·수집 묶음에서 촬영 시각이 가장 가까운 512x512 사진"""
    t = shot_time(row["sample_id"])
    cands = [(abs((tt - t).total_seconds()), r) for tt, r in pool.get(group_key(row), [])
             if r["sample_id"] != row["sample_id"]]
    if not cands:
        return None, None
    gap, best = min(cands, key=lambda c: c[0])
    return best, gap


def compare_with_neighbor(img_path, nb_path):
    """OpenCV로 507 사진과 이웃 512 사진을 비교한다.
    반환: (가장 잘 맞는 세로 위치, 그 위치의 유사도, 512로 늘렸을 때 유사도)"""
    import cv2

    small = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)   # 507 x 512
    big = cv2.imread(str(nb_path), cv2.IMREAD_GRAYSCALE)      # 512 x 512
    if small is None or big is None or small.shape[1] != big.shape[1] or small.shape[0] > big.shape[0]:
        return None, None, None
    # 잘림 가설: 507 사진을 512 사진 안에서 위아래로 밀어 보며 정규화 상관계수 계산
    res = cv2.matchTemplate(big, small, cv2.TM_CCOEFF_NORMED)  # shape (6, 1)
    _, crop_score, _, loc = cv2.minMaxLoc(res)
    offset = loc[1]
    # 축소 가설: 507 사진을 512로 늘려서 같은 크기로 비교
    stretched = cv2.resize(small, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR)
    stretch_score = float(cv2.matchTemplate(big, stretched, cv2.TM_CCOEFF_NORMED)[0, 0])
    return offset, float(crop_score), stretch_score


def render(img_path, boxes, json_size, out_path):
    """같은 사진에 세 가설의 박스를 각각 그려 가로로 이어 붙인다."""
    import cv2
    import numpy as np

    img = cv2.imread(str(img_path))
    h_real = img.shape[0]
    jw, jh = json_size
    tiles = []
    for name, color, fy in (
        ("H1 as-is", (0, 0, 255), lambda y: y),
        ("H2 y-5", (0, 200, 0), lambda y: y - (jh - h_real)),
        ("H3 scaled", (255, 120, 0), lambda y: y * h_real / jh),
    ):
        t = img.copy()
        for _, (x, y, w, h) in boxes:
            y0, y1 = fy(y), fy(y + h)
            cv2.rectangle(t, (int(round(x)), int(round(y0))), (int(round(x + w)), int(round(y1))), color, 1)
        cv2.putText(t, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        tiles.append(t)
    gap = np.full((h_real, 6, 3), 40, dtype=np.uint8)
    cv2.imwrite(str(out_path), np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", action="store_true", help="이웃 사진과 OpenCV로 비교한다")
    ap.add_argument("--render", type=int, default=0, metavar="N", help="N장을 가설별로 그려 저장한다")
    args = ap.parse_args()

    rows = read_rows()
    print(f"전체 {len(rows)}장의 이미지 크기와 json 크기를 비교합니다...")

    mismatched, normal_rows = [], []
    normal_touch, normal_boxes = 0, 0   # 크기가 정상인 사진에서 박스가 아래쪽 5픽셀 안까지 내려오는 비율 (비교 기준)
    for r in rows:
        w, h = image_size(DATA / r["image_path"])
        json_size, boxes = load_label(DATA / r["label_path"])
        if (w, h) != tuple(json_size):
            mismatched.append((r, (w, h), json_size, boxes))
        else:
            normal_rows.append(r)
            for _, (x, y, bw, bh) in boxes:
                normal_boxes += 1
                normal_touch += (y + bh) > h - 5

    print(f"\n[크기가 다른 사진] {len(mismatched)}장")
    print("  실제 크기 x json 크기:", dict(Counter(f"{s[0]}x{s[1]} vs {j[0]}x{j[1]}" for _, s, j, _ in mismatched)))
    print("  공정/분할:", dict(Counter(f"{r['process']}/{r['split']}" for r, *_ in mismatched)))
    print("  수집 묶음:", dict(Counter(f"{r['collect_status']}/{r['collect_type']}" for r, *_ in mismatched)))
    print("  촬영 날짜:", dict(sorted(Counter(shot_time(r["sample_id"]).date().isoformat() for r, *_ in mismatched).items())))

    # 1) 좌표 검사
    over, total_boxes, imgs_over = 0, 0, 0
    max_bottom = []
    for r, (w, h), _, boxes in mismatched:
        bottoms = [y + bh for _, (x, y, bw, bh) in boxes]
        max_bottom.append(max(bottoms))
        n_over = sum(b > h + 0.5 for b in bottoms)
        over += n_over
        total_boxes += len(bottoms)
        imgs_over += n_over > 0
    print("\n[1) 좌표 검사]")
    print(f"  박스 {total_boxes}개 중 아래쪽 끝이 실제 높이를 넘는 박스: {over}개 (사진 {imgs_over}장)")
    if max_bottom:
        mb = sorted(max_bottom)
        print(f"  사진별 박스 아래쪽 끝의 최댓값: 최소 {mb[0]:.1f}, 중앙값 {mb[len(mb) // 2]:.1f}, 최대 {mb[-1]:.1f}")
    print(f"  (비교 기준) 크기가 정상인 사진에서 박스가 아래쪽 5픽셀 안까지 내려오는 비율: "
          f"{normal_touch}/{normal_boxes} = {normal_touch / max(1, normal_boxes):.2%}")

    # 2) 이웃 사진 비교
    results = {}
    if args.match:
        print("\n[2) 이웃 사진 비교] (유사도 1.0 = 완전히 같음)")
        pool = build_pool(normal_rows)
        for r, *_ in mismatched:
            nb, gap = find_neighbor(r, pool)
            if nb is None:
                results[r["sample_id"]] = (None, None, None, None, None)
                continue
            off, cs, ss = compare_with_neighbor(DATA / r["image_path"], DATA / nb["image_path"])
            results[r["sample_id"]] = (nb["sample_id"], gap, off, cs, ss)
        usable = [v for v in results.values() if v[3] is not None and max(v[3], v[4]) >= SIM_OK]
        print(f"  이웃을 찾은 사진: {sum(v[0] is not None for v in results.values())}장, "
              f"유사도 {SIM_OK} 이상으로 근거가 되는 사진: {len(usable)}장")
        if usable:
            votes = Counter()
            for _, _, off, cs, ss in usable:
                if ss > cs:
                    votes["H3 축소"] += 1
                elif off == 0:
                    votes["H1 아래가 잘림"] += 1
                elif off == 5:
                    votes["H2 위가 잘림"] += 1
                else:
                    votes[f"기타 (세로 위치 {off})"] += 1
            print("  가설별 사진 수:", dict(votes))
        else:
            print("  근거로 쓸 만큼 비슷한 이웃 사진이 없습니다. 1) 좌표 검사와 3) 사진으로 판단하세요.")

    # 결과 목록 저장
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "q9_list.csv", "w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["sample_id", "process", "split", "collect_status", "collect_type", "real_size", "json_size",
                     "n_boxes", "max_box_bottom", "boxes_over_real_height",
                     "neighbor_id", "neighbor_gap_sec", "best_offset", "crop_similarity", "stretch_similarity"])
        for r, (w, h), (jw, jh), boxes in mismatched:
            bottoms = [y + bh for _, (x, y, bw, bh) in boxes]
            nb = results.get(r["sample_id"], (None,) * 5)
            fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)
            wr.writerow([r["sample_id"], r["process"], r["split"], r["collect_status"], r["collect_type"],
                         f"{w}x{h}", f"{jw}x{jh}", len(boxes), f"{max(bottoms):.1f}",
                         sum(b > h + 0.5 for b in bottoms), *(fmt(v) for v in nb)])
    print("\n목록 저장:", OUT / "q9_list.csv")

    # 3) 가설별로 그리기
    if args.render:
        rdir = OUT / "render"
        rdir.mkdir(exist_ok=True)
        # 박스가 아래쪽에 가까운 사진일수록 차이가 잘 보이므로 그 순서로 고른다
        pick = sorted(mismatched, key=lambda m: -max(y + bh for _, (x, y, bw, bh) in m[3]))[: args.render]
        for r, _, json_size, boxes in pick:
            render(DATA / r["image_path"], boxes, json_size, rdir / f"{r['sample_id']}.jpg")
        print(f"그린 사진: {len(pick)}장 ->", rdir)
        print("  빨강=H1(그대로), 초록=H2(y-5), 주황=H3(축소). 박스가 부품·패드 테두리에 가장 잘 맞는 쪽을 고르세요.")

    print("\n[판단 기준]")
    print("  - 1)에서 실제 높이를 넘는 박스가 있으면 bbox는 512 기준으로 그려진 것이다.")
    print("  - 2)에서 H1이 많으면: 좌표 그대로, 실제 크기로 나누고 경계를 자른다")
    print("  - 2)에서 H2가 많으면: y에서 5를 뺀 뒤 실제 크기로 나눈다")
    print("  - 2)에서 H3이 많으면: json 크기(512)로 나눈다")
    print("  - 차이는 최대 5픽셀(높이의 약 1%)이라, 근거가 불분명하면 89장을 학습에서 빼도 된다.")


if __name__ == "__main__":
    main()
