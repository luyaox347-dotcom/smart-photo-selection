"""Review saved pure-quality top three, with blinded labels and fixed framing prompt."""
from __future__ import annotations
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.multimodal import LocalQwenReview, review_candidates, REVIEW_SEED, QWEN_MODEL_ID

PROMPT = ('请比较同一场景的候选照片，选择构图最合理、最值得保留的一张。重点检查主体是否被不合理截断、'
          '主体位置与画面边缘、前景背景的取舍、留白和视觉平衡。人物照片同时考虑表情动作。'
          '不要机械偏好横图、竖图或主体更大的图，不要编造不可见细节。'
          '只返回 JSON，selected_label 为所选字母，reason 用一句中文描述可核对的构图差别。')

def main():
    root = Path('outputs/experiments/testA_quality_baseline')
    out = Path('outputs/experiments/testA_quality_qwen_composition')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with LocalQwenReview(log_path=out/'qwen.log', timeout=180) as reviewer:
        def complete(payload):
            payload['messages'][1]['content'][0]['text'] = PROMPT
            return reviewer.complete(payload)
        for path in sorted(root.glob('A*/scores.json')):
            d=json.loads(path.read_text()); images={r['image_id']:r for r in d['images']}
            top=d['ranking'][:3]; baseline=images[top[0]['image_id']]['source_id']
            seed=REVIEW_SEED ^ int.from_bytes(hashlib.sha256(path.parent.name.encode()).digest()[:4], 'big')
            started=perf_counter()
            decision=review_candidates([images[r['image_id']]['image_path'] for r in top], complete=complete, order_seed=seed)
            selected=images[decision['selected_image_id']]['source_id']
            row=dict(group=path.parent.name,baseline=baseline,selected=selected,baseline_hit=baseline=='GT',review_hit=selected=='GT',gt_in_top3=any(images[r['image_id']]['source_id']=='GT' for r in top),status=decision['status'],reason=decision['reason'],error=decision['error'],seconds=round(perf_counter()-started,2))
            rows.append(row)
            (out/'progress.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
            print(json.dumps(row,ensure_ascii=False),flush=True)
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(groups=len(rows),baseline_hits=sum(r['baseline_hit'] for r in rows),review_hits=sum(r['review_hit'] for r in rows),successful_reviews=sum(r['status']=='success' for r in rows),corrected=[r['group'] for r in rows if not r['baseline_hit'] and r['review_hit']],regressed=[r['group'] for r in rows if r['baseline_hit'] and not r['review_hit']],gt_in_top3=sum(r['gt_in_top3'] for r in rows),prompt=PROMPT,model=QWEN_MODEL_ID,seed=REVIEW_SEED)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
