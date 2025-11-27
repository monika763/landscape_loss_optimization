# models/trainer.py
import torch
from torch import nn, optim


def evaluate_once(model, data_loader, criterion, device):
    """Run one full pass on a loader and return (avg_loss, accuracy%)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size

            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += batch_size

    avg_loss = total_loss / max(total, 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc


def train(
    model,
    train_loader,
    test_loader,
    epochs=10,
    lr=0.1,
    momentum=0.9,
    weight_decay=5e-4,
    save_path=None,
    device=None,
    log_interval=100,
):
    """
    Simple training loop for classification models.

    Returns:
        best_acc: best test accuracy seen during training
    """
    # choose device automatically if not given
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader, start=1):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += batch_size

            # optional mini-logging
            if batch_idx % log_interval == 0:
                print(
                    f"Epoch [{epoch}/{epochs}] "
                    f"Step [{batch_idx}/{len(train_loader)}] "
                    f"Loss: {running_loss / total:.4f}"
                )

        train_loss = running_loss / max(total, 1)
        train_acc = 100.0 * correct / max(total, 1)

        # evaluate on test/val set
        test_loss, test_acc = evaluate_once(model, test_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%"
        )

        scheduler.step()

        # save best model (by test accuracy)
        if save_path is not None and test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), save_path)

    return best_acc
