import math
import numpy as np


class Cluster:
    def __init__(self, node_num, num_gpus_per_node, num_cpus_per_node):
        self.num_gpus_per_node = num_gpus_per_node
        self.num_cpus_per_node = num_cpus_per_node
        self.node_num = node_num
        self.node_list = []
        self.init_node()
        self.total_gpus = num_gpus_per_node * node_num * 100
        self.total_cpus = num_cpus_per_node * node_num * 100

    def init_node(self):
        for i in range(self.node_num):
            node = Node(i, self.num_gpus_per_node, self.num_cpus_per_node)
            self.node_list.append(node)

    def get_node(self, node_id):
        for i in self.node_list:
            if i.node_name == node_id:
                return i

    def free_gpus(self):
        return sum(node.free_gpus for node in self.node_list)

    def free_cpus(self):
        return sum(node.free_cpus for node in self.node_list)

    def avail_node_list(self, job):
        avail_node_list = []
        node_num, cpu_num, gpu_num = job["node_num"], job["cpu_num"], job["gpu_num"]
        for node in self.node_list:
            if node.virtual_allocate_gpu(cpu_num, gpu_num, job):
                avail_node_list.append(node)
        return avail_node_list

    def busy_node_list(self):
        busy_node_list = []
        for node in self.node_list:
            if node.job_num > 0:
                busy_node_list.append(node)
        return busy_node_list

    def release_resource(self, job):
        nodes_list = job["nodes"]
        for dict in nodes_list:
            for i, gpu_list in dict.items():
                node = self.get_node(i)
                assert node.node_name == i
                assert node.release_gpu(gpu_list, job)
        return True

    def idle_node_num(self):
        list = []
        for node in self.node_list:
            if node.job_num == 0:
                list.append(node)
        return len(list)

    def busy_node_num(self):
        list = []
        for node in self.node_list:
            if node.job_num > 0:
                list.append(node)
        return len(list)

    def check_node_cpu_util(self):
        list = []
        total = 0
        for node in self.node_list:
            list.append(node.free_cpus)
            total += node.num_cpus * 100
        if list:
            return 1 - np.sum(list) / total
        else:
            return 0

    def check_node_active_cpu_util(self):
        list = []
        total = 0
        for node in self.node_list:
            if node.free_cpus < node.num_cpus * 100:
                list.append(node.free_cpus)
                total += node.num_cpus * 100
        if list:
            return 1 - np.sum(list) / total
        else:
            return 0

    def check_node_gpu_util(self):
        list = []
        total = 0
        for node in self.node_list:
            for k, v in node.node_gpu_res.items():
                if v == 100:
                    list.append(v)
                total += 100
        return 1 - np.sum(list) / total

    def check_node_frag(self):
        total_gpu = 0
        cnt = 0
        for node in self.node_list:
            if node.free_gpus == self.num_gpus_per_node * 100:
                continue
            total_gpu += node.num_gpus
            for k, v in node.node_gpu_res.items():
                if v == 100:
                    cnt += 1
        return cnt / total_gpu if total_gpu != 0 else 1


class Node:
    def __init__(self, node_name, num_gpus, num_cpus):
        self.node_name = node_name
        self.num_gpus = num_gpus
        self.num_cpus = num_cpus

        self.job_num = 0
        self.free_cpus = num_cpus * 100
        self.free_gpus = num_gpus * 100

        self.node_job_dict = {}
        self.node_gpu_dict = self.init_gpu_state(0) # gpu id -> job id
        self.node_gpu_res = self.init_gpu_state(1)
        self.history = (0, 0, 0)

    @property
    def gpu_job_num(self):
        total = 0
        for job, allocate_gpus in self.node_job_dict.items():
            if job.__getitem__("gpu_num") != 0:
                total += 1
        return total

    def init_gpu_state(self, type):
        gdict = {}
        for i in range(self.num_gpus):
            if type == 0:
                gdict.update({i: []})
            elif type == 1:
                gdict.update({i: 100})
            else:
                gdict.update({i: 0})
        return gdict

    """allocate"""
    def virtual_allocate_gpu(self, num_cpu, num_gpu, job):
        if num_gpu > self.free_gpus or num_cpu > self.free_cpus:
            return False

        allocate_gpus = []
        toallocate = num_gpu
        for k, v in self.node_gpu_res.items():
            if toallocate == 0:
                break
            if toallocate < 100 and v >= toallocate and \
                    job not in self.node_gpu_dict[k]:
                allocate_gpus.append(k)
                toallocate = 0
            elif v == 100 and job not in self.node_gpu_dict[k]:
                allocate_gpus.append(k)
                toallocate -= 100

        if math.ceil(num_gpu / 100) != len(allocate_gpus):
            return False
        return True

    def allocate_gpu(self, num_cpu, num_gpu, job):
        assert num_gpu <= self.free_gpus
        self.job_num += 1
        allocate_gpus = []
        toallocate = num_gpu

        for k, v in self.node_gpu_res.items():
            if toallocate == 0:
                break
            if toallocate < 100 and v >= toallocate and job not in self.node_gpu_dict[k]:
                allocate_gpus.append(k)
                self.node_gpu_dict[k].append(job)
                self.node_gpu_res[k] -= toallocate
                toallocate = 0
            elif v == 100 and job not in self.node_gpu_dict[k]:
                allocate_gpus.append(k)
                self.node_gpu_dict[k].append(job)
                self.node_gpu_res[k] -= 100
                toallocate -= 100

        self.free_cpus -= num_cpu
        assert self.free_cpus >= 0
        self.free_gpus -= num_gpu

        assert math.ceil(num_gpu / 100) == len(allocate_gpus)
        self.node_job_dict.update({job: allocate_gpus})

        return allocate_gpus

    """release"""
    def release_gpu(self, gpu_list, job):
        assert self.free_gpus + job["gpu_num"] <= self.num_gpus * 100
        self.free_gpus += job["gpu_num"]
        assert self.free_cpus + job["cpu_num"] <= self.num_cpus * 100
        self.free_cpus += job["cpu_num"]

        self.job_num -= 1

        for i in gpu_list:
            assert isinstance(i, int)
            self.node_gpu_dict[i].remove(job)
            if job["gpu_num"] < 100:
                self.node_gpu_res[i] += job["gpu_num"]
            else:
                self.node_gpu_res[i] = 100
            assert self.node_gpu_res[i] <= 100

        self.node_job_dict.pop(job)

        return True

    def count_gpu_frag(self):
        cnt = 0
        if self.free_gpus == self.num_gpus * 100:
            return 0
        for k, v in self.node_gpu_res.items():
            if v == 100:
                cnt += 1
        return cnt

