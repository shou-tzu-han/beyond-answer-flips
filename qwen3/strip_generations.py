# WHY: The Qwen3 generation files are large (long thinking traces). Every number in Appendix H needs only
#      the extracted answers, gold answers, finish reasons and token counts, so a copy without the generation
#      text is small enough to release and still reproduces the appendix without a GPU.
# PROCESS: read a Qwen3 output file (one JSON object per line); drop every field whose name ends in
#          "generation"; write the rest to the output file; print line counts and sizes.
# RESULT: e.g. "7053 lines, 95.2 MB -> 2.1 MB" and the stripped file at the output path.
#         score_qwen3.py and check_qwen3_reorder.py run on the stripped file unchanged.
import json, sys, os
src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(src) as fi, open(dst, "w") as fo:
    for l in fi:
        if not l.strip(): continue
        r = {k: v for k, v in json.loads(l).items() if not k.endswith("generation")}
        fo.write(json.dumps(r) + "\n"); n += 1
print(f"{n} lines, {os.path.getsize(src)/1e6:.1f} MB -> {os.path.getsize(dst)/1e6:.1f} MB")
