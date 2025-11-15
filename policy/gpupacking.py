import operator
from .drr import K8sEnv
from .policy import Policy


"""
    score rule, from high to low:
    case-1. use shared GPUs: return maxNodeScore - freeGPUMemRatioOnUsedGpu/10, capped in the range [maxNodeScore/2, maxNodeScore]
    case-2. use free GPUs on a used node: return maxNodeScore/2 - fullyFreeGpuNumToUse, capped in the range [maxNodeScore/3, maxNodeScore/2]
    case-3. use free GPUs on a free node: return maxNodeScore/3 - freeGpuNum, capped in the range [minNodeScore, maxNodeScore/3]
"""
class GPUPacking(Policy):
    def __init__(self, trace, cluster, log_dir, logger, start_ts, args):
        super(GPUPacking, self).__init__(trace, cluster, log_dir, logger, start_ts, args)
        self.name = "gpupacking"
        self.env = K8sEnv(cluster, args)
        self.reward = []

    def node_virtual_handle(self, node, job):
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        fully_free_gpu_num_to_use = 0
        gpu_to_use = []
        gpu_list = node.node_gpu_res
        sorted_indices = sorted(enumerate(gpu_list), key=lambda x: x[1])
        sorted_index = [item[0] for item in sorted_indices]
        for idx in sorted_index:
            if gpu_num == 0:
                break
            gpu_left = gpu_list[idx]
            if gpu_num < 100 and gpu_num <= gpu_left:
                gpu_num = 0
                gpu_to_use.append(idx)
                if gpu_left == 100:
                    fully_free_gpu_num_to_use += 1
            elif gpu_left == 100:
                gpu_num -= 100
                gpu_to_use.append(idx)
                fully_free_gpu_num_to_use += 1
        return gpu_num, fully_free_gpu_num_to_use, gpu_to_use

    def consolidateSelect(self, job):
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        self.avail_nodes = self.cluster.avail_node_list(job)
        if len(self.avail_nodes) < node_num:
            return False, []
        scores = {}
        MaxNodeScore = 100

        for node in self.avail_nodes:
            scores[node.node_name] = 0
            if gpu_num == 0:
                continue
            if node.free_gpus / 100 == node.num_gpus:
                scores[node.node_name] = MaxNodeScore / 3 - node.free_gpus / 100
                continue

            gpu_num_res, fully_free_gpu_num_to_use, gpu_to_use = self.node_virtual_handle(node, job)
            if gpu_num_res != 0:
                scores[node.node_name] = -1
                continue

            if fully_free_gpu_num_to_use > 0:
                scores[node.node_name] = MaxNodeScore / 2 - fully_free_gpu_num_to_use
                continue

            free_gpu_ratio_on_used_gpu = 0
            for idx in gpu_to_use:
                free_gpu_ratio_on_used_gpu += node.node_gpu_res[idx] / 10
            scores[node.node_name] = MaxNodeScore - free_gpu_ratio_on_used_gpu

        scores = dict(sorted(scores.items(), key=operator.itemgetter(1), reverse=True))

        alloc_nodes = []
        for node_name in scores:
            score = scores[node_name]
            if score == -1:
                return False, alloc_nodes
            elif score >= 0:
                node = self.cluster.get_node(node_name)
                alloc_nodes.append((node, cpu_num, gpu_num))
                node_num -= 1

            if node_num == 0:
                break

        if node_num > 0:
            return False, alloc_nodes

        return True, alloc_nodes

    def place(self, job):
        select_flag, alloc_nodes = self.consolidateSelect(job)

        """ Bind """
        res = self.bind(select_flag, alloc_nodes, job)

        if res:
            state_, reward, done = self.env.step(0)
            self.reward.append(reward)
            if done:
                self.env.reset()
                self.reward = []
        return res

    def bind(self, select_flag, alloc_nodes, job):
        """ Bind """
        if select_flag:
            gang_schedule = True
            for (node, req_cpu, req_gpu) in alloc_nodes:
                res = node.virtual_allocate_gpu(req_cpu, req_gpu, job)
                if not res:
                    gang_schedule = False
                    break

            if gang_schedule:
                for (node, req_cpu, req_gpu) in alloc_nodes:
                    allocate_gpus = node.allocate_gpu(req_cpu, req_gpu, job)
                    job["nodes"].append({node.node_name: allocate_gpus})
                return True
            else:
                return False
        else:
            return False

    def simulate(self):
        prev_index = 0

        while self.end_job_num != self.total_job_num:
            new_job_num = 0

            """1. Check & Release End Jobs"""
            run_ls = self.run_list.copy()
            for job in run_ls:
                if job["remain"] <= 0:
                    job["status"] = "end"
                    job["end_time"] = self.time
                    self.end_job_num += 1
                    if job["gpu_num"] > 0:
                        self.end_gpu_job_num += 1
                    if job["gpu_num"] >= 100 :
                        self.end_non_share_gpu_job_num += 1
                    self.cluster.release_resource(job)
                    self.run_list.remove(job)
                    self.moveRequest = True
                else:
                    job["remain"] -= job["rate"]

            """2. Check New Jobs"""
            # New Job
            for idx in range(prev_index, self.total_job_num):
                job = self.trace.job_list[idx]
                if job["toskip"]:
                    prev_index = idx + 1
                    self.end_job_num += 1
                    continue

                if job["submit_time"] == self.time:
                    self.submit_jobs += 1
                    job["status"] = "pend"
                    self.que_list.append(job)
                    prev_index = idx
                    new_job_num += 1
                elif job["submit_time"] > self.time:
                    break

            """3. Sort Job According to Priority"""
            if self.moveRequest:
                unschedulableQ = self.unschedulableQ.copy()
                for job in unschedulableQ:
                    if self.time - job["unschedulabletime"] >= job["backofftime"]:
                        self.que_list.append(job)
                        self.unschedulableQ.remove(job)
                    else:
                        self.backOffQ.append(job)
                        self.unschedulableQ.remove(job)

            if self.time % 1 == 0:
                backOffQ = self.backOffQ.copy()
                for job in backOffQ:
                    if self.time - job["unschedulabletime"] >= job["backofftime"]:
                        self.que_list.append(job)
                        self.backOffQ.remove(job)

            if self.time % 30 == 0:
                unschedulableQ = self.unschedulableQ.copy()
                for job in unschedulableQ:
                    if self.time - job["unschedulabletime"] >= 60:
                        self.que_list.append(job)
                        self.unschedulableQ.remove(job)

            self.que_list.sort(key=lambda x: x.__getitem__("submit_time"))

            """4. Allocate Job"""
            que_ls = self.que_list.copy()
            for job in que_ls:
                if self.place(job):
                    job["start_time"] = self.time
                    job["end_time"] = job["start_time"] + job["duration"]
                    job["queue"] = self.time - job["submit_time"]
                    job["status"] = "run"
                    self.que_list.remove(job)
                    self.run_list.append(job)
                    self.moveRequest = False
                else:
                    self.unschedulableQ.append(job)
                    job["unschedulabletime"] = self.time
                    job["retry"] += 1
                    job["backofftime"] = min(2 ** job["retry"], 10)
                    self.que_list.remove(job)

            """5. Log & Result Recorder"""
            self.log_runtime()

            self.time += 1

        self.log_recorder(self.name)
