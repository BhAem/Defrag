import copy
import math
import operator
import numpy as np

from .drr import K8sEnv
from .policy import Policy


class FGD(Policy):
    def __init__(self, trace, cluster, log_dir, logger, start_ts, args):
        super(FGD, self).__init__(trace, cluster, log_dir, logger, start_ts, args)
        self.name = "fgd"
        self.env = K8sEnv(cluster, args)
        self.reward = []

    def canNodeHostPodOnGpuCore(self, node, target_job):
        num_gpu = target_job.gpu_num
        if num_gpu > node.free_gpus:
            return False

        allocate_gpus = []
        toallocate = num_gpu
        for k, v in node.node_gpu_res.items():
            if toallocate == 0:
                break
            if toallocate < 100 and v >= toallocate:
                allocate_gpus.append(k)
                toallocate = 0
            elif v == 100:
                allocate_gpus.append(k)
                toallocate -= 100

        if math.ceil(num_gpu / 100) != len(allocate_gpus):
            return False
        return True

    def getNodePodFrag(self, node, target_job):
        if target_job.gpu_num == 0:
            if node.free_cpus >= target_job.cpu_num:
                return "XLSatisfied"
            else:
                return "XRLackCPU"

        if self.canNodeHostPodOnGpuCore(node, target_job):
            if node.free_cpus >= target_job.cpu_num:
                return "Q3Satisfied"
            else:
                return "Q4LackCpu"
        else:
            if node.free_cpus >= target_job.cpu_num:
                return "Q2LackGpu"
            else:
                return "Q1LackBoth"

    def getGpuFragMilliByNodeResAndPodRes(self, node, target_job):
        gpu_frag = 0
        req_gpu = target_job.gpu_num

        for k, v in node.node_gpu_res.items():
            if v < req_gpu:
                gpu_frag += v

        return gpu_frag

    def nodeFragAmountScore(self, node):
        frag_amount = {"Q1LackBoth": 0, "Q2LackGpu": 0, "Q3Satisfied": 0, "Q4LackCpu": 0, "XLSatisfied": 0, "XRLackCPU": 0}
        for job_dict in self.trace.typical_jobs:
            percentage = job_dict["Percentage"]
            target_job = job_dict["TargetJob"]
            frag_type = self.getNodePodFrag(node, target_job)
            gpu_left_total = node.free_gpus
            if frag_type == "Q3Satisfied": # Part of GPUs are treated as Lack GPU fragment
                gpu_frag = self.getGpuFragMilliByNodeResAndPodRes(node, target_job)
                frag_amount["Q2LackGpu"] += percentage * gpu_frag
                frag_amount["Q3Satisfied"] += percentage * (gpu_left_total - gpu_frag)
            else: # Q1, Q2, XL, XR, NA => all idle GPU resources are treated as fragment
                frag_amount[frag_type] += percentage * gpu_left_total
        out = 0
        for k, v in frag_amount.items():
            if k != "Q3Satisfied":
                out += v
        return out

    def node_virtual_handle(self, node, job):
        new_node = copy.deepcopy(node)
        new_node.allocate_gpu(job["cpu_num"], job["gpu_num"], job)
        return new_node

    def node_virtual_handle2(self, node, job, idx):
        new_node = copy.deepcopy(node)
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        new_node.node_gpu_res[idx] -= gpu_num
        assert new_node.node_gpu_res[idx] >= 0
        new_node.free_gpus -= gpu_num
        new_node.free_cpus -= cpu_num
        assert new_node.free_gpus >= 0
        assert new_node.free_cpus >= 0
        return new_node

    def sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def consolidateSelect(self, job):
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        self.avail_nodes = self.cluster.avail_node_list(job)
        if len(self.avail_nodes) < node_num:
            return False, []
        MaxNodeScore = 100
        scores = {}

        for node in self.avail_nodes:
            scores[node.node_name] = 0
            node_frag_score = self.nodeFragAmountScore(node)
            if 0 < gpu_num < 100:
                score, gpuId = 0, ""
                for k, v in node.node_gpu_res.items():
                    if node.node_gpu_res[k] >= gpu_num:
                        new_node = self.node_virtual_handle2(node, job, k)
                        new_node_frag_score = self.nodeFragAmountScore(new_node)
                        fragScore = self.sigmoid((node_frag_score - new_node_frag_score) / 1000) * MaxNodeScore
                        if gpuId == "" or fragScore > score:
                            score = fragScore
                            gpuId = str(k)
                        del new_node
                scores[node.node_name] = score
            else:
                new_node = self.node_virtual_handle(node, job)
                new_node_frag_score = self.nodeFragAmountScore(new_node)
                del new_node
                scores[node.node_name] = self.sigmoid((node_frag_score - new_node_frag_score) / 1000) * MaxNodeScore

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
