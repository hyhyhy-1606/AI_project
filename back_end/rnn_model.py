import torch
import torch.nn as nn

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(RNN, self).__init__()
        self.hidden_size = hidden_size
        self.h2h = nn.Linear(input_size + hidden_size, hidden_size)
        self.h2o = nn.Linear(input_size + hidden_size, output_size)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, input_seq, hidden):
        """
        input_seq: [seq_len, batch, input_size]
        hidden: [batch, hidden_size]
        """
        seq_len, batch_size, _ = input_seq.size()
        outputs = []

        for t in range(seq_len):
            combined = torch.cat((input_seq[t], hidden), dim=1)
            hidden = torch.tanh(self.h2h(combined))
            output = self.h2o(combined)
            output = self.softmax(output)
            outputs.append  (output)

        outputs = torch.stack(outputs)
        return outputs, hidden

    def init_hidden(self, batch_size):
        return torch.zeros(batch_size, self.hidden_size)