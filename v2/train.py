"""只用训练组更新共享 CLT；单独评估各语义位置的重建误差。"""
from collections import Counter
import random

import torch
import torch.nn.functional as F

from common import batches, dump
from network import Batch, CLT, ROLES, forward


def new_clt(cfg, model):
    if min(cfg["layers"]) < 0 or max(cfg["layers"]) >= len(model.model.layers):
        raise ValueError("Layer index outside target model")
    return CLT(cfg["layers"], model.config.hidden_size, cfg["features"], cfg["k"]).cuda()


@torch.no_grad()
def fit_means(model, layers, rows, size):
    sums, counts = {}, Counter()
    for items in batches(rows, size):
        batch = Batch(items)
        trace = forward(model, batch, layers, need_logits=False)
        for role in ("all", *ROLES):
            for layer in layers:
                values = batch.select(trace.targets[layer], role)
                key = (role, layer)
                sums[key] = sums.get(key, 0) + values.sum(dim=0, dtype=torch.float64)
                counts[key] += len(values)
    return {key: (sums[key] / n).float() for key, n in counts.items()}


@torch.no_grad()
def reconstruct(model, clt, means, rows, size):
    totals = {}
    for items in batches(rows, size):
        batch = Batch(items)
        trace = forward(model, batch, clt.layers, clt, need_logits=False)
        for layer in clt.layers:
            estimated = clt.decode(layer, trace.features)
            for role in ("all", *ROLES):
                key = (role, layer)
                true = batch.select(trace.targets[layer], role).float()
                if not len(true):
                    continue
                pred = batch.select(estimated, role)
                active = batch.select(trace.features[layer], role)
                acc = totals.setdefault(key, [0, 0, 0., 0., 0])
                acc[0] += len(true)
                acc[1] += true.numel()
                acc[2] += (true - pred).square().sum(dtype=torch.float64).item()
                acc[3] += (true - means[key]).square().sum(dtype=torch.float64).item()
                acc[4] += active.count_nonzero().item()
    return [dict(role=role, layer=layer, tokens=n, elements=elements, mse=sse/elements,
                 training_mean_mse=base/elements, mean_nonzero=nonzero/n)
            for (role, layer), (n, elements, sse, base, nonzero) in totals.items()]


def train(model, cfg, rows, explore, out, metadata):
    clt = new_clt(cfg, model)
    optim = torch.optim.AdamW(clt.parameters(), lr=cfg["learning_rate"])
    rng = random.Random(cfg["seed"])
    seen, step = 0, 0
    budget, size = cfg["token_budget"], cfg["batch_size"]
    counts, history = Counter(), []
    while seen < budget:
        order = list(rows)
        rng.shuffle(order)
        for items in batches(order, size):
            batch = Batch(items)
            trace = forward(model, batch, clt.layers, need_logits=False)
            # 各层共用同一有效 token 索引；最后一批只消费剩余预算。
            b, t = batch.mask.nonzero(as_tuple=True)
            if len(b) > budget - seen:
                choice = torch.randperm(len(b), device=b.device)[:budget-seen]
                b, t = b[choice], t[choice]
            used = torch.bincount(b, minlength=len(items)).tolist()
            for row, n in zip(items, used):
                counts[row["condition"]] += n
            inputs = {s: trace.inputs[s][b, t] for s in clt.layers}
            pred, _ = clt(inputs)
            loss = sum(F.mse_loss(pred[s], trace.targets[s][b, t].float()) for s in clt.layers)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite reconstruction loss")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            seen += len(b)
            step += 1
            if step == 1 or step % 25 == 0 or seen == budget:
                history.append(dict(step=step, tokens=seen, loss=loss.item()))
                print(history[-1], flush=True)
            if seen == budget:
                break
    clt.eval()
    means = fit_means(model, clt.layers, rows, size)
    metrics = reconstruct(model, clt, means, explore, size)
    torch.save(dict(weights=clt.state_dict(), means=means, config=cfg, metadata=metadata),
               out / "clt.pt")
    dump(out / "training.json", dict(tokens=seen, steps=step, condition_tokens=counts,
                                     history=history, decoder_paths=list(clt.dec), explore=metrics))
