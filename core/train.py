import argparse
import csv
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.number_line import NumberLine
from core.operators import OPERATORS, PHASES
from core.toy_transformer import ToyTransformer

DEFAULT_ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def resolve_phases(operators, phases):
    operators = list(operators)
    unknown = [name for name in operators if name not in OPERATORS]
    if unknown:
        raise ValueError(f"unknown operators {unknown}; known: {sorted(OPERATORS)}")
    if phases is None:
        phases = ["train"] * len(operators)
    phases = list(phases)
    if len(phases) != len(operators):
        raise ValueError(
            f"got {len(phases)} phases for {len(operators)} operators; "
            "pass one phase per operator"
        )
    bad = [p for p in phases if p not in PHASES]
    if bad:
        raise ValueError(f"unknown phases {bad}; known: {list(PHASES)}")
    train_ops = [n for n, p in zip(operators, phases) if p == "train"]
    finetune_ops = [n for n, p in zip(operators, phases) if p == "finetune"]
    if not train_ops:
        raise ValueError("at least one operator must have phase 'train'")
    return train_ops, finetune_ops


def resolve_new_positions(alphas, d_task, n_new_items, positions, seed):
    if positions is not None:
        positions = list(positions)
        if len(positions) != n_new_items:
            raise ValueError(
                f"got {len(positions)} new positions for {n_new_items} new items; "
                "pass one position per new item"
            )
        bad = [q for q in positions if not 0 <= q <= d_task]
        if bad:
            raise ValueError(f"new positions {bad} are outside [0, {d_task}]")
        return {alpha: sorted(positions) for alpha in alphas}
    rng = random.Random(seed)
    return {
        alpha: sorted(rng.sample(range(5, d_task - 5), n_new_items)) for alpha in alphas
    }


def build_line(d_task, alpha, seed, operators):
    line = NumberLine(d=d_task, alpha=alpha, distinct_operands=True, seed=seed)
    for name in operators:
        spec = OPERATORS[name]
        line.add_operator_token(name, spec["fn"], arity=spec["arity"])
    return line


def uniform_mirror(line, seed):
    mirror = NumberLine(
        d=line.d,
        alpha=0.0,
        item_names=line.items,
        distinct_operands=True,
        seed=seed,
    )
    for name, op in line.operators.items():
        mirror.add_operator_token(name, op["fn"], arity=op["arity"], weight=op["weight"])
    return mirror


def eval_set(line, operators, n_eval, seed):
    mirror = uniform_mirror(line, seed)
    return mirror.training_instances(n_eval, operators=operators, distinct=True)


def new_item_eval(line, operators, new_items, old_items, n_eval, seed):
    seqs = []
    for name in operators:
        arity = line.operators[name]["arity"]
        if arity == 2:
            seqs += [
                [name, a, b, line.evaluate(name, [a, b])]
                for t in new_items
                for o in old_items
                for a, b in ((t, o), (o, t))
            ]
        else:
            mirror = uniform_mirror(line, seed)
            seqs += [
                s
                for s in mirror.training_instances(n_eval, operators=[name], distinct=True)
                if any(t in new_items for t in s[1 : 1 + arity])
            ]
    return seqs


def group_by_length(instances):
    groups = {}
    for seq in instances:
        groups.setdefault(len(seq), []).append(seq)
    return [groups[k] for k in sorted(groups)]


@torch.no_grad()
def instance_correct(model, instances, chunk=512):
    out = [False] * len(instances)
    index = {id(seq): i for i, seq in enumerate(instances)}
    model.eval()
    for group in group_by_length(instances):
        for i in range(0, len(group), chunk):
            part = group[i : i + chunk]
            data = model.as_tensor(part)
            pred = model(data)[:, -2].argmax(dim=-1)
            hit = (pred == data[:, -1]).tolist()
            for seq, ok in zip(part, hit):
                out[index[id(seq)]] = bool(ok)
    return out


def per_item_scores(model, line, instances):
    scores = {}
    for seq, ok in zip(instances, instance_correct(model, instances)):
        arity = line.operators[seq[0]]["arity"]
        for token in seq[1 : 1 + arity]:
            hits, total = scores.get(token, (0, 0))
            scores[token] = (hits + int(ok), total + 1)
    return scores


def score_or_blank(scores, token):
    hits, total = scores.get(token, (0, 0))
    return ("" if total == 0 else hits / total), total


def write_item_csv(path, rows):
    fields = [
        "alpha",
        "item",
        "position",
        "is_new",
        "train_count",
        "item_frequency",
        "base_acc",
        "base_n",
        "retention_acc",
        "retention_n",
        "new_item_acc",
        "new_item_n",
        "held_out_acc",
        "held_out_n",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def accuracy_mixed(model, instances):
    groups = group_by_length(instances)
    if len(groups) == 1:
        return model.accuracy(groups[0])
    total = sum(len(g) for g in groups)
    return sum(model.accuracy(g) * len(g) for g in groups) / total


def stream_batches(line, operators, n_examples, batch_size, rng):
    seen = 0
    while seen < n_examples:
        name = rng.choice(operators)
        size = min(batch_size, n_examples - seen)
        batch = [line.make_instance(name, distinct=True) for _ in range(size)]
        seen += len(batch)
        yield batch


def sample_weighted(items, weights, n, rng):
    pool = list(items)
    pool_weights = list(weights)
    picked = []
    for _ in range(n):
        i = rng.choices(range(len(pool)), weights=pool_weights, k=1)[0]
        picked.append(pool.pop(i))
        pool_weights.pop(i)
    return picked


def novel_instance(line, name, new_items, old_items, old_weights, rng):
    arity = line.operators[name]["arity"]
    operands = sample_weighted(old_items, old_weights, arity - 1, rng)
    operands.insert(rng.randrange(arity), rng.choice(new_items))
    sequence = [name, *operands, line.evaluate(name, operands)]
    line.token_counts.update(sequence)
    return sequence


def novel_batches(
    line, operators, new_items, old_items, old_weights, n_examples, batch_size, rng
):
    seen = 0
    while seen < n_examples:
        name = rng.choice(operators)
        size = min(batch_size, n_examples - seen)
        batch = [
            novel_instance(line, name, new_items, old_items, old_weights, rng)
            for _ in range(size)
        ]
        seen += len(batch)
        yield batch


def stream_fit(model, batches, lr, verbose=False):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    history = []
    for step, batch in enumerate(batches):
        loss = model.loss(model.as_tensor(batch))
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
        if verbose:
            print(f"step {step + 1}  loss {history[-1]:.4f}")
    return history


def train_toy_model(
    d_task=100,
    n_train=40000,
    batch_size=64,
    lr=3e-4,
    n_eval=2000,
    model_seed=0,
    n_new_items=1,
    n_fine_tune=5,
    alphas=DEFAULT_ALPHAS,
    operators=("RIGHT_OF",),
    operator_phases=None,
    d_model=128,
    n_layers=3,
    n_heads=4,
    n_ctx=64,
    position_seed=123,
    new_item_positions=None,
    eval_seed=999,
    output_dir="outputs",
    save_weights=False,
    verbose=True,
):
    operators = list(operators)
    train_ops, finetune_ops = resolve_phases(operators, operator_phases)
    alphas = list(alphas)
    tune_ops = finetune_ops or train_ops

    new_positions = resolve_new_positions(
        alphas, d_task, n_new_items, new_item_positions, position_seed
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(model_seed)
    model = ToyTransformer(
        "qwen2", d_model=d_model, n_layers=n_layers, n_heads=n_heads, n_ctx=n_ctx
    )

    results = {}
    item_rows = []
    for k, alpha in enumerate(alphas):
        line = build_line(d_task, alpha, k, operators)

        torch.manual_seed(model_seed)
        model.reset()
        model.add_task("numberline", tokens=line.vocab, alpha=alpha)

        eval_data = eval_set(line, train_ops, n_eval, eval_seed)

        line.reset_counts()
        stream_fit(
            model,
            stream_batches(line, train_ops, n_train, batch_size, random.Random(k)),
            lr,
        )
        base_acc = accuracy_mixed(model, eval_data)
        base_scores = per_item_scores(model, line, eval_data)
        train_counts = {t: line.token_counts[t] for t in line.items}
        frequencies = {t: line.item_frequency(t) for t in line.items}
        seen = sum(1 for t in line.items if line.token_counts[t] > 0)

        positions = new_positions[alpha]
        old_items = list(line.items)
        old_weights = [line.item_frequency(t) for t in old_items]
        new_items = line.add_new_item_token(
            [f"new{i}" for i in range(n_new_items)],
            ranks=list(range(n_new_items)),
            positions=positions,
        )
        model.add_tokens(new_items)

        new_eval = new_item_eval(
            line, tune_ops, new_items, old_items, n_eval, eval_seed
        )
        held_out_eval = (
            eval_set(line, finetune_ops, n_eval, eval_seed) if finetune_ops else None
        )

        before = accuracy_mixed(model, new_eval)
        held_before = (
            accuracy_mixed(model, held_out_eval) if held_out_eval is not None else None
        )
        stream_fit(
            model,
            novel_batches(
                line,
                tune_ops,
                new_items,
                old_items,
                old_weights,
                n_fine_tune,
                batch_size,
                random.Random(position_seed + k),
            ),
            lr,
        )
        after = accuracy_mixed(model, new_eval)
        held_after = (
            accuracy_mixed(model, held_out_eval) if held_out_eval is not None else None
        )
        retention = accuracy_mixed(model, eval_data)
        retention_scores = per_item_scores(model, line, eval_data)
        new_scores = per_item_scores(model, line, new_eval)
        held_scores = (
            per_item_scores(model, line, held_out_eval)
            if held_out_eval is not None
            else {}
        )

        for token in old_items + list(new_items):
            base_a, base_n = score_or_blank(base_scores, token)
            ret_a, ret_n = score_or_blank(retention_scores, token)
            new_a, new_n = score_or_blank(new_scores, token)
            held_a, held_n = score_or_blank(held_scores, token)
            item_rows.append(
                {
                    "alpha": alpha,
                    "item": token,
                    "position": line.position[token],
                    "is_new": int(token in new_items),
                    "train_count": train_counts.get(token, 0),
                    "item_frequency": frequencies.get(token, ""),
                    "base_acc": base_a,
                    "base_n": base_n,
                    "retention_acc": ret_a,
                    "retention_n": ret_n,
                    "new_item_acc": new_a,
                    "new_item_n": new_n,
                    "held_out_acc": held_a,
                    "held_out_n": held_n,
                }
            )

        if save_weights:
            torch.save(model.state_dict(), out_dir / f"weights_alpha{alpha}.pt")

        results[alpha] = {
            "base_acc": base_acc,
            "seen": seen,
            "positions": positions,
            "before": before,
            "after": after,
            "retention": retention,
            "held_out_before": held_before,
            "held_out_after": held_after,
            "train_operators": train_ops,
            "finetune_operators": finetune_ops,
        }
        if verbose:
            msg = (
                f"alpha {alpha:<4} | base accuracy: {base_acc:.3f} "
                f"|  % items seen {seen}/{d_task} | new item at {positions} "
                f"| novel token accuracy: {before:.3f} -> {after:.3f}"
            )
            if finetune_ops:
                msg += (
                    f" | held out {','.join(finetune_ops)}: "
                    f"{held_before:.3f} -> {held_after:.3f}"
                )
            print(msg)

    csv_path = out_dir / "per_item_scores.csv"
    write_item_csv(csv_path, item_rows)
    if verbose:
        print(f"wrote {len(item_rows)} item rows to {csv_path}")

    return results


def main(argv=None):
    parser = argparse.ArgumentParser(prog="train")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train_toy_model")
    p.add_argument("--d-task", type=int, default=100)
    p.add_argument("--n-train", type=int, default=40000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-eval", type=int, default=2000)
    p.add_argument("--model-seed", type=int, default=0)
    p.add_argument("--n-new-items", type=int, default=1)
    p.add_argument("--n-fine-tune", type=int, default=5)
    p.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    p.add_argument(
        "--operators", nargs="+", choices=sorted(OPERATORS), default=["RIGHT_OF"]
    )
    p.add_argument("--operator-phases", nargs="+", choices=list(PHASES), default=None)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-ctx", type=int, default=64)
    p.add_argument("--position-seed", type=int, default=123)
    p.add_argument("--new-item-positions", type=int, nargs="+", default=None)
    p.add_argument("--eval-seed", type=int, default=999)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--save-weights", action="store_true")
    p.add_argument("--quiet", action="store_true")

    args = parser.parse_args(argv)
    kwargs = {k: v for k, v in vars(args).items() if k not in ("command", "quiet")}
    train_toy_model(verbose=not args.quiet, **kwargs)


if __name__ == "__main__":
    main()
