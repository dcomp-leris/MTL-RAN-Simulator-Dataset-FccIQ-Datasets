# -----------------------------
# Training Functions 
# -----------------------------
def train_one_epoch(model, data_loader, optimizer, device,
                    reg_criterion, cls_criterion, uncertainty_weighter):
    model.train()
    uncertainty_weighter.train()

    total_loss = total_reg_loss = total_cls_loss = 0.0
    individual_reg_losses = {name: 0.0 for name in REG_TARGETS}
    accumulated_weights = None
    count = 0

    for X_batch, y_reg_batch, y_cls_batch in data_loader:
        count += 1
        X_batch     = X_batch.to(device)
        y_reg_batch = y_reg_batch.to(device)
        y_cls_batch = y_cls_batch.to(device).float().squeeze(-1)   # (B,)

        optimizer.zero_grad()
        reg_pred, cls_pred = model(X_batch)
        cls_pred_sq = cls_pred.squeeze(-1)   # (B,)

        rsrp_loss = reg_criterion(reg_pred[:, 0], y_reg_batch[:, 0])
        rsrq_loss = reg_criterion(reg_pred[:, 1], y_reg_batch[:, 1])
        sinr_loss = reg_criterion(reg_pred[:, 2], y_reg_batch[:, 2])
        cls_loss  = cls_criterion(cls_pred_sq, y_cls_batch)

        individual_reg_losses['RSRP'] += rsrp_loss.item()
        individual_reg_losses['RSRQ'] += rsrq_loss.item()
        individual_reg_losses['SINR'] += sinr_loss.item()

        task_losses = [rsrp_loss, rsrq_loss, sinr_loss, cls_loss]
        total_batch_loss, batch_weights = uncertainty_weighter(task_losses)

        if hasattr(model, 'get_cross_stitch_reg'):
            total_batch_loss = total_batch_loss + model.get_cross_stitch_reg()

        total_batch_loss.backward()
        optimizer.step()

        total_loss     += total_batch_loss.item()
        total_reg_loss += (rsrp_loss + rsrq_loss + sinr_loss).item() / 3.0
        total_cls_loss += cls_loss.item()

        if accumulated_weights is None:
            accumulated_weights = dict(batch_weights)
        else:
            for k in batch_weights:
                accumulated_weights[k] += batch_weights[k]

    if count == 0:
        return None

    return {
        'total_loss':        total_loss      / count,
        'reg_loss':          total_reg_loss  / count,
        'cls_loss':          total_cls_loss  / count,
        'individual_losses': {k: v / count for k, v in individual_reg_losses.items()},
        'uw_weights':        {k: v / count for k, v in accumulated_weights.items()},
    }


def validate_model(model, data_loader, device, reg_criterion, cls_criterion):
    model.eval()
    total_loss = total_reg_loss = total_cls_loss = 0.0
    correct = total = 0
    individual_reg_losses = {name: 0.0 for name in REG_TARGETS}
    count = 0

    with torch.no_grad():
        for X_batch, y_reg_batch, y_cls_batch in data_loader:
            count += 1
            X_batch     = X_batch.to(device)
            y_reg_batch = y_reg_batch.to(device)
            y_cls_batch = y_cls_batch.to(device).float().squeeze(-1)

            reg_pred, cls_pred = model(X_batch)
            cls_pred_sq = cls_pred.squeeze(-1)   # (B,)

            rsrp_loss = reg_criterion(reg_pred[:, 0], y_reg_batch[:, 0])
            rsrq_loss = reg_criterion(reg_pred[:, 1], y_reg_batch[:, 1])
            sinr_loss = reg_criterion(reg_pred[:, 2], y_reg_batch[:, 2])
            reg_loss  = (rsrp_loss + rsrq_loss + sinr_loss) / 3.0
            cls_loss  = cls_criterion(cls_pred_sq, y_cls_batch)

            individual_reg_losses['RSRP'] += rsrp_loss.item()
            individual_reg_losses['RSRQ'] += rsrq_loss.item()
            individual_reg_losses['SINR'] += sinr_loss.item()

            total_loss     += (reg_loss + cls_loss).item()
            total_reg_loss += reg_loss.item()
            total_cls_loss += cls_loss.item()

            predicted = (torch.sigmoid(cls_pred_sq) >= 0.5).long()
            y_cls_int = y_cls_batch.long()
            total   += y_cls_int.size(0)
            correct += (predicted == y_cls_int).sum().item()

    if count == 0:
        return None

    return {
        "total_loss":            total_loss     / count,
        "regression_loss_total": total_reg_loss / count,
        "classification_loss":   total_cls_loss / count,
        "regression_losses":     {k: v / count for k, v in individual_reg_losses.items()},
        "accuracy":              100 * correct / total if total > 0 else 0.0,
    }


def evaluate_and_visualize(model, test_loader, device, reg_criterion, cls_criterion,
                            basepath, model_name="test"):
    model.eval()
    preds_reg, preds_cls_logits = [], []
    real_y_reg, real_y_cls      = [], []

    with torch.no_grad():
        for X_batch, y_reg_batch, y_cls_batch in test_loader:
            reg_pred, cls_pred = model(X_batch.to(device))
            preds_reg.append(reg_pred.cpu())
            preds_cls_logits.append(cls_pred.squeeze(-1).cpu())
            real_y_reg.append(y_reg_batch.cpu())
            real_y_cls.append(y_cls_batch.cpu())

    preds_reg_np  = torch.cat(preds_reg,         dim=0).numpy()
    real_y_reg_np = torch.cat(real_y_reg,        dim=0).numpy()
    logits_np     = torch.cat(preds_cls_logits,  dim=0).numpy()
    real_y_cls_np = torch.cat(real_y_cls,        dim=0).numpy().flatten()

    preds_cls_labels = (1 / (1 + np.exp(-logits_np)) >= 0.5).astype(int)

    for i, target_name in enumerate(REG_TARGETS):
        plt.figure(figsize=(20, 5))
        plt.plot(real_y_reg_np[:, i], 'g:', label=f'{target_name} ground truth', linewidth=2)
        plt.plot(preds_reg_np[:, i],  'r-', label=f'{target_name} prediction',   linewidth=2)
        plt.xlabel('Sample Index'); plt.ylabel(target_name)
        plt.legend(); plt.grid(True, alpha=0.3)
        plt.title(f'{model_name.upper()} - {target_name} Prediction vs Ground Truth')
        plt.savefig(f"{basepath}/test_curves/{model_name}_{target_name}.png", dpi=150, bbox_inches='tight')
        plt.close()

    x = np.arange(len(preds_cls_labels))
    plt.figure(figsize=(20, 5))
    plt.plot(x, real_y_cls_np,    'go-', label='True', alpha=0.7)
    plt.plot(x, preds_cls_labels, 'ro-', label='Pred', alpha=0.7)
    plt.xlabel('Sample Index'); plt.ylabel('Class')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.title(f'{model_name.upper()} - Classification Predictions')
    plt.savefig(f"{basepath}/test_curves/{model_name}_classification.png", dpi=150, bbox_inches='tight')
    plt.close()

    plot_confusion_matrix(real_y_cls_np, preds_cls_labels, model_name, basepath)
    return real_y_cls_np, preds_cls_labels

