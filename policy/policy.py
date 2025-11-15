import numpy as np
import pandas as pd


class Policy:
    def __init__(self, trace, cluster, log_dir, logger, start_ts, args):
        self.args = args
        self.cluster = cluster
        self.log_dir = log_dir
        self.trace = trace
        self.logger = logger
        self.start_ts = start_ts

        self.total_job_num = self.trace.job_num()
        self.que_list = []  # Pending Jobs
        self.backOffQ = []
        self.unschedulableQ = []
        self.overheadQ = []
        self.moveRequest = False
        self.run_list = []  # Running Jobs
        self.pre_end_job_num = 0
        self.end_job_num = 0
        self.end_gpu_job_num = 0
        self.end_non_share_gpu_job_num = 0
        self.time = start_ts

        # Time Sequence Recorder
        self.time_list = []
        self.submit_jobs_list = []
        self.total_gpu_num = []
        self.idle_gpu_num = []

        self.run_job_num = []
        self.end_job_num_list = []
        self.end_gpu_job_num_list = []
        self.end_non_share_gpu_job_num_list = []
        self.pend_job_num = []
        self.unschedulabeq_job_num = []
        self.backoffq_job_num = []

        self.total_node_num = []
        self.idle_node_num = []
        self.busy_node_num = []
        self.idle_node_frag = []

        self.cpu_util = []
        self.cpu_util_active = []
        self.gpu_util = []
        self.frag = []
        self.frag_rate = []
        self.record = []

        self.submit_jobs = 0

    def ckpt_overhead(self, job):
        """Preemption Overhead Note

        ckpt_overhead = checkpoint_time + job_cold_start_time;

        Average preemption overhead measured by Tiresias (Section 5.2.4): 62s (13724/221)

        We use an optimistic estimation for each job preemption.
        """
        gpu_num, node_num = job.__getitem__("gpu_num"), job.__getitem__("node_num")
        gpu_num /= 100
        total_gpu = node_num * gpu_num
        if total_gpu <= 8:
            return 40
        else:
            return 60

    def runtime_log(self):
        self.logger.info(
            f"T: {int(self.time)} | TJ: {self.total_job_num} | EJ: {self.end_job_num} | RJ: {len(self.run_list)} | PJ: {len(self.que_list)} | BJ: {len(self.backOffQ)} | UJ: {len(self.unschedulableQ)} | "
            f"Frag: {round(self.cluster.check_node_frag(), 3)} | GPU: {round(self.cluster.check_node_gpu_util(), 3)} | No: {self.cluster.idle_node_num()}"
        )

    """Simulation Result Recorder"""
    def log_recorder(self, policy_name):
        job_list = [job for job in self.trace.job_list if job["toskip"] == 0]
        df = pd.DataFrame(job_list)

        if len(df) == 0:
            print("No Job")
            raise NotImplementedError

        df["jct"] = df["end_time"] - df["submit_time"]
        avg_jct = round(df["jct"].mean(), 2)
        avg_que = round(df["queue"].mean(), 2)
        self.logger.info(f"Makespan: {self.time}")
        self.logger.info(f"P99 queue: {df['queue'].quantile(0.99)}")
        df["slowdown"] = df["jct"] / df["duration"]
        slowdown2 = df["jct"] / df["duration"]
        self.logger.info(f"P99 slowdown: {slowdown2.quantile(0.99)}")
        self.logger.info(f"Mean slowdown: {slowdown2.mean()}")
        self.logger.info(f"Average JCT: {avg_jct} | Average Queue: {avg_que}")

        df.to_csv(f"{self.log_dir}/{policy_name}_{self.args.num_node}_{self.args.interarrival_time}_result.csv", index=False)

        # Time Sequence
        seq_dict = {
            "time": self.time_list,
            "running_job_num": self.run_job_num,
            "end_job_num": self.end_job_num_list,
            "pending_job_num": self.pend_job_num,
            "unschedulableq_job_num": self.unschedulabeq_job_num,
            "backoffq_job_num": self.backoffq_job_num,

            "total_gpu_num": self.total_gpu_num,
            "idle_gpu_num": self.idle_gpu_num,
            "gpu_util": self.gpu_util,

            "total_node_num": self.total_node_num,
            "idle_node_num": self.idle_node_num,
            "busy_node_num": self.busy_node_num,
            "idle_node_frag": self.idle_node_frag,

            "cpu_util": self.cpu_util,
            "cpu_util_active": self.cpu_util_active,
            "frag": self.frag
        }

        seq = pd.DataFrame(seq_dict)
        throughput = round(seq["running_job_num"].mean(), 2)
        gpu_util0 = round(seq["gpu_util"].mean(), 2)
        idle_node_frag = round(seq["idle_node_frag"].mean(), 2)
        cpu_util = round(seq["cpu_util"].mean(), 2)
        self.logger.info(f"GPU Util: {gpu_util0}，"
                         f"CPU Util: {cpu_util}，"
                         f"Throughput: {throughput}，Idle Node Frag: {idle_node_frag}")
        seq.to_csv(f"{self.log_dir}/{policy_name}_{self.args.num_node}_{self.args.interarrival_time}_seq.csv", index=False)

    def seq_recorder(self):
        self.time_list.append(self.time)
        self.submit_jobs_list.append(self.submit_jobs)
        self.total_gpu_num.append(self.cluster.total_gpus)
        self.idle_gpu_num.append(self.cluster.free_gpus())

        self.run_job_num.append(len(self.run_list))
        self.end_job_num_list.append(self.end_job_num)
        self.end_gpu_job_num_list.append(self.end_gpu_job_num)
        self.end_non_share_gpu_job_num_list.append(self.end_non_share_gpu_job_num)
        self.pend_job_num.append(len(self.que_list))
        self.unschedulabeq_job_num.append(len(self.unschedulableQ))
        self.backoffq_job_num.append(len(self.backOffQ))

        self.total_node_num.append(self.cluster.node_num)
        self.idle_node_num.append(self.cluster.idle_node_num())
        self.busy_node_num.append(self.cluster.busy_node_num())
        self.idle_node_frag.append(round(self.idle_node_num[-1] / self.total_node_num[-1], 3))

        self.cpu_util.append(round(self.cluster.check_node_cpu_util(), 3))
        self.cpu_util_active.append(round(self.cluster.check_node_active_cpu_util(), 3))
        self.gpu_util.append(round(self.cluster.check_node_gpu_util(), 3))
        self.frag.append(round(self.cluster.check_node_frag(), 3))

    def log_runtime(self):
        if self.time % 60 == 0:
            self.seq_recorder()
        if self.time % 600 == 0:
            self.runtime_log()

        time_line = 24 * 3600
        time_threshold = 3600

        if self.time % time_threshold == 0:
            self.logger.info(f"======================= Current Time: {self.time}(s), {self.time / 3600}(h) Submit Jobs: {self.submit_jobs} =======================")
            job_list = [job for job in self.trace.job_list if job["toskip"] == 0 and job["status"] == "end"]
            df = pd.DataFrame(job_list)

            if len(df) == 0:
                self.logger.info(f"TJ: {self.total_job_num} | EJ: {self.end_job_num} | RJ: {len(self.run_list)} | PJ: {len(self.que_list)+len(self.backOffQ)+len(self.unschedulableQ)} | Average JCT: {0} | Average Queue: {0}")
            else:
                df["jct"] = df["end_time"] - df["submit_time"]
                avg_jct = round(df["jct"].mean(), 4)
                avg_que = round(df["queue"].mean(), 4)
                p99_queue = round(df['queue'].quantile(0.99), 4)
                slowdown = df["jct"] / df["duration"]
                p99_slowdown = round(slowdown.quantile(0.99), 4)
                self.logger.info(f"TJ: {self.total_job_num} | EJ: {self.end_job_num} | RJ: {len(self.run_list)} | PJ: {len(self.que_list)+len(self.backOffQ)+len(self.unschedulableQ)} | Average JCT: {avg_jct} | Average Queue: {avg_que} | P99 Slowdown: {p99_slowdown} | P99 Queue: {p99_queue}")

            seq_dict = {
                "time": self.time_list,
                "running_job_num": self.run_job_num,
                "end_job_num": self.end_job_num_list,
                "end_gpu_job_num": self.end_gpu_job_num_list,
                "end_non_share_gpu_job_num": self.end_non_share_gpu_job_num_list,
                "pending_job_num": self.pend_job_num,
                "unschedulableq_job_num": self.unschedulabeq_job_num,
                "backoffq_job_num": self.backoffq_job_num,

                "total_gpu_num": self.total_gpu_num,
                "idle_gpu_num": self.idle_gpu_num,
                "gpu_util": self.gpu_util,

                "total_node_num": self.total_node_num,
                "idle_node_num": self.idle_node_num,
                "busy_node_num": self.busy_node_num,
                "idle_node_frag": self.idle_node_frag,

                "cpu_util": self.cpu_util,
                "cpu_util_active": self.cpu_util_active,
                "frag": self.frag
            }

            seq = pd.DataFrame(seq_dict)
            gpu_util0 = round(seq["gpu_util"].mean(), 4)
            idle_node_frag = round(seq["idle_node_frag"].mean(), 4)
            cpu_util = round(seq["cpu_util"].mean(), 4)
            condition = (seq["time"] >= self.time-time_threshold)
            seq2 = seq[condition]
            if len(seq2) == 0:
                frag = 0
            else:
                frag = seq2["frag"].mean().round(4)

            if self.time >= time_line:
                self.frag_rate.append(frag)

            self.logger.info(f"Frag: {frag}，"
                             f"Mean Frag: {np.mean(self.frag_rate) if self.time >= time_line else 0}，"
                             f"GPU Util: {gpu_util0}，"
                             f"CPU Util: {cpu_util}，"
                             f"Idle Node Frag: {idle_node_frag}")

            self.record.append(self.end_job_num)
