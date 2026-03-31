# import tarfile, os

# extract_path = '/Users/remonecarter/projects/gestify'

# for tgz in ["videos01(1).tgz", "Copy of videos02.tgz", "Copy of videos03.tgz", "Copy of videos04.tgz", "Copy of videos05.tgz"]:
#     with tarfile.open(os.path.join(extract_path, tgz), "r:gz") as tar:
#         tar.extractall(path=extract_path)

# print("Extraction complete!")



import os
import cv2
import tarfile

from numpy import extract

# extract_path = '/Users/remonecarter/projects/gestify'
# annotations_file = '/Users/remonecarter/projects/gestify/Annot_List.txt'
# dataset_out = os.path.join(extract_path, "IPN_dataset")

# os.makedirs(dataset_out, exist_ok=True)

# gesture_map = {
#     "G01": "open",
#     "G02": "close",
#     "G03": "throw_up",
#     "G04": "throw_down",
#     "G05": "throw_left",
#     "G06": "throw_right",
#     "G07": "open_twice",
#     "G08": "close_twice",
#     "G09": "up",
#     "G10": "down",
#     "G11": "left",
#     "G12": "right",
#     "G13": "zoom",
#     "B0A": "background_a",
#     "B0B": "background_b",
#     "D0X": "discard"
# }
# skip_background = True  # set False if you want to include B0A/B0B/D0X
# video_dirs = [os.path.join(extract_path, d) for d in ["videos"]]
# def find_video_path(base_name):
#     """Find the .avi file by base name across known dirs."""
#     for vd in video_dirs:
#         candidate = os.path.join(vd, base_name + ".avi")
#         #print("looking for:", candidate)
#         if os.path.exists(candidate):
#             return candidate
#     return None

# def extract_clip(video_path, start_frame, end_frame, out_path):
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         print(f"⚠️ Could not open {video_path}")
#         return False

#     fps = cap.get(cv2.CAP_PROP_FPS)
#     width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     if fps <= 0:
#         fps = 30  # fallback

#     fourcc = cv2.VideoWriter_fourcc(*"XVID")  # AVI codec
#     out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
#     if not out.isOpened():
#         print(f"⚠️ Could not open VideoWriter for {out_path}")
#         cap.release()
#         return False

#     frame_idx = 0
#     wrote = 0
#     while True:
#         ret, frame = cap.read()
#         if not ret or frame_idx > end_frame:
#             break
#         if frame_idx >= start_frame:
#             out.write(frame)
#             wrote += 1
#         frame_idx += 1

#     out.release()
#     cap.release()

#     if wrote == 0:
#         print(f"⚠️ No frames written for {out_path} (range {start_frame}-{end_frame})")
#         return False

#     return True

# # --- Process annotations ---
# total_rows = 0
# made_clips = 0
# missing_videos = 0
# skipped_rows = 0

# with open(annotations_file, "r") as f:
#     for line in f:
#         line = line.strip()
#         if not line or "," not in line:
#             continue

#         # Format: video,label,id,t_start,t_end,frames
#         parts = line.split(",")
#         if len(parts) < 6:
#             skipped_rows += 1
#             continue

#         base_name, label_code, sample_id, t_start, t_end, frames = parts
#         total_rows += 1

#         if skip_background and label_code in {"B0A", "B0B", "D0X"}:
#             skipped_rows += 1
#             continue
#         gesture_label = gesture_map.get(label_code, label_code)
#         video_path = find_video_path(base_name)
#         if video_path is None:
#             missing_videos += 1
#             print(f"❌ Missing video for base '{base_name}'")
#             continue

#         gesture_dir = os.path.join(dataset_out, gesture_label)
#         os.makedirs(gesture_dir, exist_ok=True)

#         start, end = int(t_start), int(t_end)
#         out_name = f"{base_name}_{start}_{end}.avi"
#         out_path = os.path.join(gesture_dir, out_name)

#         ok = extract_clip(video_path, start, end, out_path)
#         if ok:
#             made_clips += 1

# print("✅ Dataset preparation complete!")
# print(f"Rows parsed: {total_rows}")
# print(f"Clips made: {made_clips}")
# print(f"Missing videos: {missing_videos}")
# print(f"Skipped rows: {skipped_rows}")

# labels = [d for d in os.listdir(dataset_out) if os.path.isdir(os.path.join(dataset_out, d))]
# print("Gesture labels:", labels)


import torch
import torchvision
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter

# Dataset: each gesture folder has clips
data_dir = "/Users/remonecarter/projects/gestify/IPN_dataset"

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

train_ds = datasets.ImageFolder(data_dir, transform=transform)
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True)

# Pretrained ResNet18
model = torchvision.models.resnet18(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, len(train_ds.classes))

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

writer = SummaryWriter(log_dir="runs/gesture_training")

# --- training loop ---
for epoch in range(30):
    running_loss = 0.0
    correct, total = 0, 0

    for imgs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(train_loader)
    acc = 100.0 * correct / total

    # log metrics to TensorBoard
    writer.add_scalar("Loss/train", avg_loss, epoch)
    writer.add_scalar("Accuracy/train", acc, epoch)

    print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.2f}%")

writer.close()


