"""
MSR-VTT Dataset Preparation Script
====================================
Converts raw MSR-VTT annotation CSV files to JSON format
required by the MsrvttDataset loader.

Usage:
    python scripts/prepare_dataset.py \
        --data_root /path/to/MSRVTT \
        --output_dir /path/to/MSRVTT

Directory structure expected:
    data_root/
        videos/               <- all .mp4 files
        msrvtt_data/
            MSRVTT_data.json
            MSRVTT_train.9k.csv
            MSRVTT_JSFUSION_test.csv
"""

import json
import csv
import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(
        description='Prepare MSR-VTT dataset annotations')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Root directory of MSR-VTT dataset')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for JSON files')
    return parser.parse_args()


def build_caption_lookup(data_json_path):
    """Build video_id -> [captions] lookup from MSRVTT_data.json."""
    with open(data_json_path, 'r') as f:
        data = json.load(f)

    caption_lookup = {}
    for s in data['sentences']:
        vid = s['video_id'] + '.mp4'
        if vid not in caption_lookup:
            caption_lookup[vid] = []
        caption_lookup[vid].append(s['caption'])

    print(f"  Loaded captions for {len(caption_lookup)} videos")
    return caption_lookup


def create_train_json(train_csv_path, caption_lookup, output_path):
    """Create train_9k.json from CSV + caption lookup."""
    train_dict = {}
    missing = 0

    with open(train_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = row['video_id'] + '.mp4'
            if vid in caption_lookup:
                train_dict[vid] = caption_lookup[vid]
            else:
                missing += 1
                print(f"  WARNING: No caption for {vid}")

    with open(output_path, 'w') as f:
        json.dump(train_dict, f, indent=2)

    print(f"  train_9k.json: {len(train_dict)} videos "
          f"({missing} missing)")
    return train_dict


def create_test_json(test_csv_path, output_path):
    """Create test_JSFUSION.json from test CSV."""
    test_dict = {}

    with open(test_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = row['video_id'] + '.mp4'
            caption = row['sentence']
            if vid not in test_dict:
                test_dict[vid] = []
            test_dict[vid].append(caption)

    with open(output_path, 'w') as f:
        json.dump(test_dict, f, indent=2)

    print(f"  test_JSFUSION.json: {len(test_dict)} videos")
    return test_dict


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("\n" + "="*50)
    print("  MSR-VTT Dataset Preparation")
    print("="*50)

    # Paths
    data_json  = os.path.join(
        args.data_root, 'msrvtt_data', 'MSRVTT_data.json')
    train_csv  = os.path.join(
        args.data_root, 'msrvtt_data', 'MSRVTT_train.9k.csv')
    test_csv   = os.path.join(
        args.data_root, 'msrvtt_data', 'MSRVTT_JSFUSION_test.csv')
    train_out  = os.path.join(args.output_dir, 'train_9k.json')
    test_out   = os.path.join(args.output_dir, 'test_JSFUSION.json')

    # Verify inputs exist
    for path in [data_json, train_csv, test_csv]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")

    print("\n[1/3] Loading caption lookup...")
    caption_lookup = build_caption_lookup(data_json)

    print("\n[2/3] Creating train_9k.json...")
    create_train_json(train_csv, caption_lookup, train_out)

    print("\n[3/3] Creating test_JSFUSION.json...")
    create_test_json(test_csv, test_out)

    print("\n" + "="*50)
    print("  Dataset preparation complete!")
    print(f"  Output files saved to: {args.output_dir}")
    print("="*50 + "\n")


if __name__ == '__main__':
    main()
