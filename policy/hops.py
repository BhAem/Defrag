import random
random.seed(42)
import operator

from .policy import Policy


class Hops(Policy):
    def __init__(self, trace, cluster, log_dir, logger, start_ts, args):
        super(Hops, self).__init__(trace, cluster, log_dir, logger, start_ts, args)
        self.name = "hops"
        self.round_time = 3600 * 1
        self.prev_round_time = 0
        self.window_size = 0

    def consolidateSelect(self, job):
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        self.avail_nodes = self.cluster.avail_node_list(job)
        if len(self.avail_nodes) < node_num:
            return False, []
        scores = {}
        req_vec = [cpu_num, gpu_num]
        weights = [0.5, 0.5]
        max_spec_vec = [self.cluster.total_cpus, self.cluster.total_gpus]

        for node in self.avail_nodes:
            scores[node.node_name] = 0
            free_vec = [node.free_cpus, node.free_gpus]
            sc = 0
            for i in range(len(req_vec)):
                sc += (free_vec[i] - req_vec[i]) / max_spec_vec[i] * weights[i]
            scores[node.node_name] = (1.0 - sc) * 100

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
        res = self.bind(select_flag, alloc_nodes, job)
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
            run_ls = self.run_list.copy()  # Avoid list.remove() issue
            for job in run_ls:
                if job["remain"] <= 0:
                    job["status"] = "end"
                    job["end_time"] = self.time
                    self.end_job_num += 1
                    if job["gpu_num"] > 0:
                        self.end_gpu_job_num += 1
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
            self.window_size = 0
            if self.time % self.round_time == 0:
                run_ls = self.run_list.copy()
                for job in run_ls:
                    job["ckpt_times"] += 1
                    job.set_ckpt_time(self.time)
                    job["status"] = "pend"
                    if job["gpu_num"] > 0:
                        job["remain"] += self.ckpt_overhead(job)
                    assert self.cluster.release_resource(job) == True
                    job["nodes"] = []
                    if job not in self.que_list:
                        self.que_list.append(job)
                    if job in self.run_list:
                        self.run_list.remove(job)
                    self.moveRequest = True


                self.prev_round_time = self.time
                que_ls = self.que_list.copy()
                total_gpus = self.cluster.total_gpus
                cur_gpus = 0
                for job in que_ls:
                    cur_gpus += job["gpu_num"]
                    self.window_size += 1
                    if cur_gpus >= total_gpus:
                        break

                que_ls2 = que_ls[:self.window_size]
                que_ls2.sort(key=lambda x: x.__getitem__("gpu_num"), reverse=True)
                for job in que_ls2:
                    if self.place(job):
                        if job["ckpt_times"] == 0:
                            job["start_time"] = self.time
                            job["queue"] = self.time - job["submit_time"]
                        else:
                            job["queue"] = job["queue"] + (self.time - job.get_ckpt_time())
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

            if self.time < self.prev_round_time + self.round_time and len(self.que_list) > 0 and self.cluster.free_gpus() > 0:
                que_ls3 = self.que_list.copy()
                que_ls3.sort(key=lambda x: x.__getitem__("gpu_num"), reverse=True)
                for job in que_ls3:
                    if self.place(job):
                        if job["ckpt_times"] == 0:
                            job["start_time"] = self.time
                            job["queue"] = self.time - job["submit_time"]
                        else:
                            job["queue"] = job["queue"] + (self.time - job.get_ckpt_time())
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
