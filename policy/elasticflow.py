import random
random.seed(42)

import numpy as np
from .drr import K8sEnv
import operator
from .policy import Policy


class ElasticFlow(Policy):
    def __init__(self, trace, cluster, log_dir, logger, start_ts, args):
        super(ElasticFlow, self).__init__(trace, cluster, log_dir, logger, start_ts, args)
        self.name = "elasticflow"
        self.env = K8sEnv(cluster, args)
        self.reward = []

    def consolidateSelect(self, job):
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        self.avail_nodes = self.cluster.avail_node_list(job)
        if len(self.avail_nodes) < node_num:
            return False, []
        scores = {}
        req_gpu = gpu_num
        max_gpus = self.cluster.total_gpus

        for node in self.avail_nodes:
            free_gpu = node.free_gpus
            sc = (free_gpu - req_gpu) / max_gpus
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

        if res:
            state_, reward, done = self.env.step(0)
            self.reward.append(reward)
            if done:
                reward_mean = np.mean(self.reward)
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
            run_ls = self.run_list.copy()  # Avoid list.remove() issue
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
                # self.moveRequest = False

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
