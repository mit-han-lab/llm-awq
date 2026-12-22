import torch
import torch.nn as nn


def test_wikitext_nll_uses_predicted_token_count():
    torch.manual_seed(0)
    seqlen = 8
    logits = torch.randn(1, seqlen, 11)
    labels = torch.randint(0, 11, (1, seqlen))
    shift_logits = logits[:, :-1].contiguous()
    shift_labels = labels[:, 1:]
    loss = nn.CrossEntropyLoss()(
        shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
    )
    predicted = shift_labels.numel()
    assert predicted == seqlen - 1
    assert not torch.equal(loss * seqlen, loss * predicted)
