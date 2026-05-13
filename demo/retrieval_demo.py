import torch, json, cv2, numpy as np, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, "/scratch/diya/projects/STAN")

VIDEO_DIR  = "/scratch/diya/data/MSRVTT/videos"
TEST_JSON  = "/scratch/diya/data/MSRVTT/test_JSFUSION.json"
OUTPUT_IMG = "/scratch/diya/retrieval_demo.png"
TOP_K = 5

print("\n" + "="*60)
print("  STAN Video-Text Retrieval Demo")
print("="*60)
print("\n  Examples you can try:")
print("  - a little girl does gymnastics")
print("  - a man is cooking in the kitchen")
print("  - fireworks exploding in the night sky")
print("  - a dog playing outside")
print("  - someone playing video games")
print()
QUERY = input("  Enter your text query: ").strip()
print("\n  Searching for: " + QUERY)
print("="*60)

with open(TEST_JSON) as f:
    test_data = json.load(f)
video_ids = list(test_data.keys())
print("\n  Total videos: " + str(len(video_ids)))

import clip
device = "cuda" if torch.cuda.is_available() else "cpu"
print("  Device: " + device)
model, preprocess = clip.load("ViT-B/32", device=device)
print("  CLIP loaded!")

text_tokens = clip.tokenize([QUERY]).to(device)
with torch.no_grad():
    text_feat = model.encode_text(text_tokens)
    text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)

print("\n  Processing " + str(len(video_ids)) + " videos...")
print("  Takes 2-3 minutes, please wait...\n")

video_features = []
valid_ids = []

for i, vid in enumerate(video_ids):
    vid_path = os.path.join(VIDEO_DIR, vid)
    if not os.path.exists(vid_path):
        continue
    cap = cv2.VideoCapture(vid_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        continue
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img_tensor = preprocess(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model.encode_image(img_tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    video_features.append(feat)
    valid_ids.append(vid)
    if (i+1) % 200 == 0:
        print("  " + str(i+1) + "/" + str(len(video_ids)) + " done...")

all_feats = torch.cat(video_features, dim=0)
similarities = (text_feat @ all_feats.T).squeeze(0).cpu().numpy()
top_indices = np.argsort(similarities)[::-1][:TOP_K]

print("\n" + "="*60)
print("  TOP " + str(TOP_K) + " RESULTS FOR: " + QUERY)
print("="*60)
for rank, idx in enumerate(top_indices):
    vid = valid_ids[idx]
    caption = test_data[vid]
    if isinstance(caption, list):
        caption = caption[0]
    print("\n  Rank " + str(rank+1) + ": " + vid)
    print("  Score  : " + str(round(float(similarities[idx]), 4)))
    print("  Caption: " + caption)

print("\n  Saving result image...")
fig, axes = plt.subplots(1, TOP_K, figsize=(22, 6))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Query: " + QUERY, fontsize=15, fontweight="bold", color="white", y=1.03)

for rank, idx in enumerate(top_indices):
    vid = valid_ids[idx]
    ax = axes[rank]
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, vid))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ret, frame = cap.read()
    cap.release()
    if ret:
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    color = "#FFD700" if rank == 0 else "#4a90d9"
    lw = 5 if rank == 0 else 2
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(lw)
    ax.set_facecolor("#0d1117")
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    caption = test_data[vid]
    if isinstance(caption, list):
        caption = caption[0]
    short = (caption[:45] + '...') if len(caption) > 45 else caption
    tlabel = 'RANK ' + str(rank+1)
    tcolor = "#FFD700" if rank == 0 else "white"
    ax.set_title(tlabel + '\nScore: ' + str(round(float(similarities[idx]),3)), color=tcolor, fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel(vid + '\n' + short, color='#8b949e', fontsize=8, labelpad=6)

plt.tight_layout()
plt.savefig(OUTPUT_IMG, dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.close()
print("\n  Done! Image saved to: " + OUTPUT_IMG)