import random
from torch.utils.data import Sampler

class RandomIdentitySampler(Sampler):
    def __init__(self, dataset, batch_size, num_instances):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_instances = num_instances

        self.index_dic = {}
        for idx, (_, pid) in enumerate(dataset.samples):
            self.index_dic.setdefault(pid, []).append(idx)

        self.pids = list(self.index_dic.keys())

    def __iter__(self):
        batch = []
        random.shuffle(self.pids)

        for pid in self.pids:
            idxs = self.index_dic[pid]
            if len(idxs) >= self.num_instances:
                batch.extend(random.sample(idxs, self.num_instances))

            if len(batch) >= self.batch_size:
                yield from batch[:self.batch_size]
                batch = []
