"""
evaluate.py -- CLI: load checkpoints and compute full evaluation metrics.

Usage:
    # Evaluate all LOSO folds (requires checkpoints from train.py)
    python evaluate.py

    # Evaluate a single subject
    python evaluate.py --subject S01

    # Also generate embedding plots (slow)
    python evaluate.py --embeddings
"""

import argparse
import os
import sys
import glob
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config                import CONFIG
from models.buy_intent_net import NeuroMktNet
from training.dataset      import make_loso_loaders, build_subject_map
from evaluation.metrics    import evaluate_subject, aggregate_results


def main():
    parser = argparse.ArgumentParser(description='NeuroMktNet evaluation')
    parser.add_argument('--data-dir',    default=CONFIG['processed_dir'])
    parser.add_argument('--ckpt-dir',    default=CONFIG['checkpoint_dir'])
    parser.add_argument('--results-dir', default=CONFIG['results_dir'])
    parser.add_argument('--subject',     default=None)
    parser.add_argument('--device',      default=None)
    parser.add_argument('--embeddings',  action='store_true',
                        help='Generate t-SNE/UMAP embedding plots (slow)')
    args = parser.parse_args()

    cfg = {
        **CONFIG,
        'processed_dir':  os.path.realpath(args.data_dir),
        'checkpoint_dir': os.path.realpath(args.ckpt_dir),
        'results_dir':    os.path.realpath(args.results_dir),
    }

    device = torch.device(args.device) if args.device else \
             torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    subject_map = build_subject_map(cfg['processed_dir'])

    if args.subject:
        subjects = [args.subject]
    else:
        subjects = sorted(subject_map.keys())

    all_results = []

    for sid in subjects:
        ckpt_path = os.path.join(cfg['checkpoint_dir'], f"best_{sid}.pt")
        if not os.path.exists(ckpt_path):
            print(f"  [{sid}] No checkpoint found at {ckpt_path}, skipping.")
            continue

        _, test_loader = make_loso_loaders(
            processed_dir = cfg['processed_dir'],
            held_out_sid  = sid,
            subject_map   = subject_map,
            batch_size    = cfg['batch_size'],
        )

        model = NeuroMktNet(cfg).to(device)
        ckpt  = torch.load(ckpt_path, map_location=device)
        # Checkpoint may be a plain state_dict (old format) or a dict with 'model' + 'threshold'
        if isinstance(ckpt, dict) and 'model' in ckpt:
            model.load_state_dict(ckpt['model'])
            threshold = ckpt.get('threshold', None)
        else:
            model.load_state_dict(ckpt)
            threshold = None

        result = evaluate_subject(sid, model, test_loader, device, cfg['results_dir'],
                                  threshold=threshold)
        all_results.append(result)

    if len(all_results) > 1:
        aggregate_results(all_results, cfg['results_dir'])

    if args.embeddings and all_results:
        _generate_embeddings(subjects, cfg, device, subject_map)


def _generate_embeddings(subjects, cfg, device, subject_map):
    """Extract shared representations and plot UMAP/t-SNE."""
    from evaluation.visualize import plot_embeddings
    from training.dataset     import NeuroMktDataset
    import glob as g

    print("\nExtracting embeddings for visualisation...")

    all_npz = sorted(g.glob(os.path.join(cfg['processed_dir'], 'S*.npz')))
    full_ds  = NeuroMktDataset(all_npz, subject_map, augment=False)
    loader   = torch.utils.data.DataLoader(
        full_ds, batch_size=128, shuffle=False, num_workers=0
    )

    # Use the last fold's model (arbitrary choice for visualisation)
    sid   = subjects[-1]
    ckpt  = os.path.join(cfg['checkpoint_dir'], f"best_{sid}.pt")
    model = NeuroMktNet(cfg).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    embeddings, labels, subj_ids = [], [], []
    with torch.no_grad():
        for eeg, et, prof, lbl, fam, subj in loader:
            out = model(eeg.to(device), et.to(device), prof.to(device), lam=0.0)
            # Extract shared representation before task head by hooking fusion output
            # For simplicity, use buy probability as a proxy scalar embedding isn't ideal
            # Instead we re-use the logit space
            emb = torch.softmax(out['buy_logits'], dim=1).cpu().numpy()
            embeddings.extend(emb)
            labels.extend(lbl.numpy())
            subj_ids.extend(subj.numpy())

    plot_embeddings(
        embeddings  = np.array(embeddings),
        labels      = np.array(labels),
        subject_ids = np.array(subj_ids),
        results_dir = cfg['results_dir'],
        method      = 'tsne',
    )


if __name__ == '__main__':
    main()
