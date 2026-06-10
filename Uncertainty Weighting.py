

class UncertaintyWeighting(nn.Module):
   
    def __init__(self, num_tasks, task_types=None):
        super().__init__()

        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        self.task_types = task_types or ['reg'] * num_tasks

    def forward(self, losses):
        
        total_loss = 0.0
        weights = {}

        for i, (loss, task_type) in enumerate(zip(losses, self.task_types)):

            sigma2 = F.softplus(self.log_vars[i])


            weight = 1.0 / (1.0 + sigma2)


            penalty = torch.log(1.0 + sigma2)


            weighted = weight * loss + penalty

            total_loss += weighted
            weights[f'task_{i}_weight'] = weight.item()
            weights[f'task_{i}_sigma2'] = sigma2.item()

        return total_loss, weights

