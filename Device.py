

import numpy as np
import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from DatasetLoad import DatasetLoad
from DatasetLoad import AddGaussianNoise
from torch import optim
import random
import copy
import time
from sys import getsizeof
# https://cryptobook.nakov.com/digital-signatures/rsa-sign-verify-examples
from Crypto.PublicKey import RSA
from hashlib import sha256
from Models import Mnist_2NN, Mnist_CNN
from Blockchain import Blockchain
import os

from dataset import CleanDataset, WindDataset
from utils.eval import Metric
from utils.common_utils import dir_check, to_device, ws, unfold_dict, dict_merge, GpuId2CudaId, Logger
from timeit import default_timer as timer



class Device:
    def __init__(self, idx, assigned_train_ds, assigned_test_dl, config, clean_data, local_batch_size, learning_rate, loss_func, opti, network_stability, net, dev, miner_acception_wait_time, miner_accepted_transactions_size_limit, validator_threshold, pow_difficulty, even_link_speed_strength, base_data_transmission_speed, even_computation_power, is_malicious, noise_variance, check_signature, not_resync_chain, malicious_updates_discount, knock_out_rounds, lazy_worker_knock_out_rounds):
        #只有前三个参数是在不同device中有区别的，其它参数由DeviceInNetwork统一设置
        self.idx = idx



        # deep learning variables
        # self.train_ds = assigned_train_ds  # TensorDataset类型，包含了data和label (12000,784) (12000)
        # self.test_dl = assigned_test_dl    #注意传的是dataloader, (10000,784) (10000)
        self.local_batch_size = local_batch_size
        self.loss_func = loss_func
        self.network_stability = network_stability
        self.net = copy.deepcopy(net)
        if opti == "SGD":
            self.opti = optim.SGD(self.net.parameters(), lr=learning_rate)
        self.dev = dev



        # in real system, new data can come in, so train_dl should get reassigned before training when that happens
        # self.train_dl = DataLoader(self.train_ds, batch_size=self.local_batch_size, shuffle=True) # 把train_dl  TensorDataset改为Dataloader*********************************************************************************************************************

        self.config = config
        self.train_dl = assigned_train_ds
        self.test_dl = assigned_test_dl    #注意传的是dataloader, (10000,784) (10000)
        self.clean_data = clean_data


        self.local_train_parameters = None
        self.initial_net_parameters = None
        self.global_parameters = None

        # blockchain variables
        self.role = None
        self.pow_difficulty = pow_difficulty
        if even_link_speed_strength:
            self.link_speed = base_data_transmission_speed
        else:
            self.link_speed = random.random() * base_data_transmission_speed
        self.devices_dict = None
        self.aio = False
        ''' simulating hardware equipment strength, such as good processors and RAM capacity. Following recorded times will be shrunk by this value of times
        # for workers, its update time
        # for miners, its PoW time
        # for validators, its validation time
        # might be able to simulate molopoly on computation power when there are block size limit, as faster devices' transactions will be accepted and verified first
        '''
        if even_computation_power:
            self.computation_power = 1
        else:
            self.computation_power = random.randint(0, 4)
        self.peer_list = set()



        # used in cross_verification and in the PoS
        self.online = True
        self.rewards = 0
        self.blockchain = Blockchain()

        # init key pair
        self.modulus = None
        self.private_key = None
        self.public_key = None
        self.generate_rsa_key()

        # black_list stores device index rather than the object
        self.black_list = set()
        self.knock_out_rounds = knock_out_rounds
        self.lazy_worker_knock_out_rounds = lazy_worker_knock_out_rounds
        self.worker_accuracy_accross_records = {}
        self.has_added_block = False
        self.the_added_block = None
        self.is_malicious = is_malicious
        self.noise_variance = noise_variance
        self.check_signature = check_signature
        self.not_resync_chain = not_resync_chain
        self.malicious_updates_discount = malicious_updates_discount

        # used to identify slow or lazy workers
        self.active_worker_record_by_round = {}
        self.untrustworthy_workers_record_by_comm_round = {}
        self.untrustworthy_validators_record_by_comm_round = {}

        # for picking PoS legitimate blockd;bs
        # self.stake_tracker = {} # used some tricks in main.py for ease of programming
        # used to determine the slowest device round end time to compare PoW with PoS round end time. If simulate under computation_power = 0, this may end up equaling infinity
        self.round_end_time = 0

        ''' For workers '''
        self.local_updates_rewards_per_transaction = 0
        self.received_block_from_miner = None
        self.accuracy_this_round = float('-inf')
        self.worker_associated_validator = None
        self.worker_associated_miner = None
        self.local_update_time = None
        self.local_total_epoch = 0

        ''' For validators '''
        self.validator_associated_worker_set = set()
        self.validation_rewards_this_round = 0
        self.accuracies_this_round = {}
        self.validator_associated_miner = None

        # when validator directly accepts workers' updates
        self.unordered_arrival_time_accepted_worker_transactions = {}
        self.validator_accepted_broadcasted_worker_transactions = None or []
        self.final_transactions_queue_to_validate = {}
        self.post_validation_transactions_queue = None or []
        self.validator_threshold = validator_threshold
        self.validator_local_accuracy = None

        ''' For miners '''
        self.miner_associated_worker_set = set()
        self.miner_associated_validator_set = set()

        # dict cannot be added to set()
        self.unconfirmmed_transactions = None or []
        self.broadcasted_transactions = None or []
        self.mined_block = None
        self.received_propagated_block = None
        self.received_propagated_validator_block = None
        self.miner_acception_wait_time = miner_acception_wait_time
        self.miner_accepted_transactions_size_limit = miner_accepted_transactions_size_limit

        # when miner directly accepts validators' updates
        self.unordered_arrival_time_accepted_validator_transactions = {}
        self.miner_accepted_broadcasted_validator_transactions = None or []
        self.final_candidate_transactions_queue_to_mine = {}
        self.block_generation_time_point = None
        self.unordered_propagated_block_processing_queue = {} # pure simulation queue and does not exist in real distributed system

        ''' For malicious node '''
        self.variance_of_noises = None or []
        

    ''' Common Methods '''

    ''' setters '''

    def set_devices_dict_and_aio(self, devices_dict, aio):
        self.devices_dict = devices_dict
        self.aio = aio
    
    def generate_rsa_key(self):
        keyPair = RSA.generate(bits=1024)
        self.modulus = keyPair.n
        self.private_key = keyPair.d
        self.public_key = keyPair.e
    
    def init_global_parameters(self):  #main中的step10，初始化全局参数
        self.initial_net_parameters = self.net.state_dict()
        self.global_parameters = self.net.state_dict()

    def assign_role(self):
        # equal probability
        role_choice = random.randint(0, 2)
        if role_choice == 0:
            self.role = "worker"
        elif role_choice == 1:
            self.role = "miner"
        else:
            self.role = "validator"

    # used for hard_assign
    def assign_miner_role(self):
        self.role = "miner"

    def assign_worker_role(self):
        self.role = "worker"

    def assign_validator_role(self):
        self.role = "validator" 

    ''' getters '''

    def return_idx(self):
        return self.idx
    
    def return_rsa_pub_key(self):
        return {"modulus": self.modulus, "pub_key": self.public_key}

    def return_peers(self):
        return self.peer_list

    def return_role(self):
        return self.role

    def is_online(self):
        return self.online

    def return_is_malicious(self):
        return self.is_malicious

    def return_black_list(self):
        return self.black_list

    def return_blockchain_object(self):
        return self.blockchain

    def return_stake(self):
        return self.rewards

    def return_computation_power(self):
        return self.computation_power

    def return_the_added_block(self):
        return self.the_added_block

    def return_round_end_time(self):
        return self.round_end_time

    ''' functions '''
    
    def sign_msg(self, msg):
        hash = int.from_bytes(sha256(str(msg).encode('utf-8')).digest(), byteorder='big')
        # pow() is python built-in modular exponentiation function
        signature = pow(hash, self.private_key, self.modulus)
        return signature

    def add_peers(self, new_peers):
        if isinstance(new_peers, Device):
            self.peer_list.add(new_peers)
        else:
            self.peer_list.update(new_peers)

    def remove_peers(self, peers_to_remove):
        if isinstance(peers_to_remove, Device):
            self.peer_list.discard(peers_to_remove)
        else:
            self.peer_list.difference_update(peers_to_remove)

    def online_switcher(self):
        old_status = self.online
        online_indicator = random.random()
        if online_indicator < self.network_stability:
            self.online = True
            # if back online, update peer and resync chain
            if old_status == False:
                print(f"{self.idx} goes back online.")
                # update peer list
                self.update_peer_list()
                # resync chain
                if self.pow_resync_chain():
                    self.update_model_after_chain_resync()
        else:
            self.online = False
            print(f"{self.idx} goes offline.")
        return self.online

    def update_peer_list(self):
        print(f"\n{self.idx} - {self.role} is updating peer list...")
        old_peer_list = copy.copy(self.peer_list)
        online_peers = set()
        for peer in self.peer_list:
            if peer.is_online():
                online_peers.add(peer)

        # for online peers, suck in their peer list
        for online_peer in online_peers:
            self.add_peers(online_peer.return_peers())

        # remove itself from the peer_list if there is
        self.remove_peers(self)
        # remove malicious peers
        removed_peers = []
        potential_malicious_peer_set = set()
        for peer in self.peer_list:
            if peer.return_idx() in self.black_list:
                potential_malicious_peer_set.add(peer)
        self.remove_peers(potential_malicious_peer_set)
        removed_peers.extend(potential_malicious_peer_set)
        # print updated peer result
        if old_peer_list == self.peer_list:
            print("Peer list NOT changed.")
        else:
            print("Peer list has been changed.")
            added_peers = self.peer_list.difference(old_peer_list)
            if potential_malicious_peer_set:
                print("These malicious peers are removed")
                for peer in removed_peers:
                    print(f"d_{peer.return_idx().split('_')[-1]} - {peer.return_role()[0]}", end=', ')
                print()
            if added_peers:
                print("These peers are added")
                for peer in added_peers:
                    print(f"d_{peer.return_idx().split('_')[-1]} - {peer.return_role()[0]}", end=', ')
                print()
            print("Final peer list:")
            for peer in self.peer_list:
                print(f"d_{peer.return_idx().split('_')[-1]} - {peer.return_role()[0]}", end=', ')
            print()
        # WILL ALWAYS RETURN TRUE AS OFFLINE PEERS WON'T BE REMOVED ANY MORE, UNLESS ALL PEERS ARE MALICIOUS...but then it should not register with any other peer. Original purpose - if peer_list ends up empty, randomly register with another device
        return False if not self.peer_list else True

    def check_pow_proof(self, block_to_check):
        # remove its block hash(compute_hash() by default) to verify pow_proof as block hash was set after pow
        pow_proof = block_to_check.return_pow_proof()
        # print("pow_proof", pow_proof)
        # print("compute_hash", block_to_check.compute_hash())
        return pow_proof.startswith('0' * self.pow_difficulty) and pow_proof == block_to_check.compute_hash()

    def check_chain_validity(self, chain_to_check):
        chain_len = chain_to_check.return_chain_length()
        if chain_len == 0 or chain_len == 1:
            pass
        else:
            chain_to_check = chain_to_check.return_chain_structure()
            for block in chain_to_check[1:]:
                if self.check_pow_proof(block) and block.return_previous_block_hash() == chain_to_check[chain_to_check.index(block) - 1].compute_hash(hash_entire_block=True):
                    pass
                else:
                    return False
        return True

    def accumulate_chain_stake(self, chain_to_accumulate):
        accumulated_stake = 0
        chain_to_accumulate = chain_to_accumulate.return_chain_structure()
        for block in chain_to_accumulate:
            accumulated_stake += self.devices_dict[block.return_mined_by()].return_stake()
        return accumulated_stake

    def resync_chain(self, mining_consensus):
        if self.not_resync_chain:
            return # temporary workaround to save GPU memory
        if mining_consensus == 'PoW':
            self.pow_resync_chain()
        else:
            self.pos_resync_chain()

    def pos_resync_chain(self): #依据累计stake处理区块链分叉情况
        print(f"{self.role} {self.idx} is looking for a chain with the highest accumulated miner's stake in the network...")
        highest_stake_chain = None
        updated_from_peer = None
        curr_chain_stake = self.accumulate_chain_stake(self.return_blockchain_object())
        for peer in self.peer_list:
            if peer.is_online():
                peer_chain = peer.return_blockchain_object()
                peer_chain_stake = self.accumulate_chain_stake(peer_chain)
                if peer_chain_stake > curr_chain_stake:
                    if self.check_chain_validity(peer_chain):
                        print(f"A chain from {peer.return_idx()} with total stake {peer_chain_stake} has been found (> currently compared chain stake {curr_chain_stake}) and verified.")
                        # Higher stake valid chain found!
                        curr_chain_stake = peer_chain_stake
                        highest_stake_chain = peer_chain
                        updated_from_peer = peer.return_idx()
                    else:
                        print(f"A chain from {peer.return_idx()} with higher stake has been found BUT NOT verified. Skipped this chain for syncing.")
        if highest_stake_chain:
            # compare chain difference
            highest_stake_chain_structure = highest_stake_chain.return_chain_structure()
            # need more efficient machenism which is to reverse updates by # of blocks
            self.return_blockchain_object().replace_chain(highest_stake_chain_structure)
            print(f"{self.idx} chain resynced from peer {updated_from_peer}.")
            #return block_iter
            return True 
        print("Chain not resynced.")
        return False

    def pow_resync_chain(self):
        print(f"{self.role} {self.idx} is looking for a longer chain in the network...")
        longest_chain = None
        updated_from_peer = None
        curr_chain_len = self.return_blockchain_object().return_chain_length()
        for peer in self.peer_list:
            if peer.is_online():
                peer_chain = peer.return_blockchain_object()
                if peer_chain.return_chain_length() > curr_chain_len:
                    if self.check_chain_validity(peer_chain):
                        print(f"A longer chain from {peer.return_idx()} with chain length {peer_chain.return_chain_length()} has been found (> currently compared chain length {curr_chain_len}) and verified.")
                        # Longer valid chain found!
                        curr_chain_len = peer_chain.return_chain_length()
                        longest_chain = peer_chain
                        updated_from_peer = peer.return_idx()
                    else:
                        print(f"A longer chain from {peer.return_idx()} has been found BUT NOT verified. Skipped this chain for syncing.")
        if longest_chain:
            # compare chain difference
            longest_chain_structure = longest_chain.return_chain_structure()
            # need more efficient machenism which is to reverse updates by # of blocks
            self.return_blockchain_object().replace_chain(longest_chain_structure)
            print(f"{self.idx} chain resynced from peer {updated_from_peer}.")
            #return block_iter
            return True 
        print("Chain not resynced.")
        return False

    def receive_rewards(self, rewards):
        self.rewards += rewards
    
    def verify_miner_transaction_by_signature(self, transaction_to_verify, miner_device_idx):
        if miner_device_idx in self.black_list:
            print(f"{miner_device_idx} is in miner's blacklist. Trasaction won't get verified.")
            return False
        if self.check_signature:
            transaction_before_signed = copy.deepcopy(transaction_to_verify)
            del transaction_before_signed["miner_signature"]
            modulus = transaction_to_verify['miner_rsa_pub_key']["modulus"]
            pub_key = transaction_to_verify['miner_rsa_pub_key']["pub_key"]
            signature = transaction_to_verify["miner_signature"]
            # verify
            hash = int.from_bytes(sha256(str(sorted(transaction_before_signed.items())).encode('utf-8')).digest(), byteorder='big')
            hashFromSignature = pow(signature, pub_key, modulus)
            if hash == hashFromSignature:
                print(f"A transaction recorded by miner {miner_device_idx} in the block is verified!")
                return True
            else:
                print(f"Signature invalid. Transaction recorded by {miner_device_idx} is NOT verified.")
                return False
        else:
            print(f"A transaction recorded by miner {miner_device_idx} in the block is verified!")
            return True
        
    def verify_block(self, block_to_verify, sending_miner):
        if not self.online_switcher():
            print(f"{self.idx} goes offline when verifying a block")
            return False, False
        verification_time = time.time()
        mined_by = block_to_verify.return_mined_by()
        if sending_miner in self.black_list:
            print(f"The miner propagating/sending this block {sending_miner} is in {self.idx}'s black list. Block will not be verified.")
            return False, False
        if mined_by in self.black_list:
            print(f"The miner {mined_by} mined this block is in {self.idx}'s black list. Block will not be verified.")
            return False, False
        # check if the proof is valid(verify _block_hash).
        if not self.check_pow_proof(block_to_verify):
            print(f"PoW proof of the block from miner {self.idx} is not verified.")
            return False, False
        # # check if miner's signature is valid
        if self.check_signature:
            signature_dict = block_to_verify.return_miner_rsa_pub_key()
            modulus = signature_dict["modulus"]
            pub_key = signature_dict["pub_key"]
            signature = block_to_verify.return_signature()
            # verify signature
            block_to_verify_before_sign = copy.deepcopy(block_to_verify)
            block_to_verify_before_sign.remove_signature_for_verification()
            hash = int.from_bytes(sha256(str(block_to_verify_before_sign.__dict__).encode('utf-8')).digest(), byteorder='big')
            hashFromSignature = pow(signature, pub_key, modulus)
            if hash != hashFromSignature:
                print(f"Signature of the block sent by miner {sending_miner} mined by miner {mined_by} is not verified by {self.role} {self.idx}.")
                return False, False
            # check previous hash based on own chain
            last_block = self.return_blockchain_object().return_last_block()
            if last_block is not None:
                # check if the previous_hash referred in the block and the hash of latest block in the chain match.
                last_block_hash = last_block.compute_hash(hash_entire_block=True)
                if block_to_verify.return_previous_block_hash() != last_block_hash:
                    print(f"Block sent by miner {sending_miner} mined by miner {mined_by} has the previous hash recorded as {block_to_verify.return_previous_block_hash()}, but the last block's hash in chain is {last_block_hash}. This is possibly due to a forking event from last round. Block not verified and won't be added. Device needs to resync chain next round.")
                    return False, False
        # All verifications done.
        print(f"Block accepted from miner {sending_miner} mined by {mined_by} has been verified by {self.idx}!")
        verification_time = (time.time() - verification_time)/self.computation_power
        return block_to_verify, verification_time

    def add_block(self, block_to_add):
        self.return_blockchain_object().append_block(block_to_add)
        print(f"d_{self.idx.split('_')[-1]} - {self.role[0]} has appened a block to its chain. Chain length now - {self.return_blockchain_object().return_chain_length()}")
        # TODO delete has_added_block
        # self.has_added_block = True
        self.the_added_block = block_to_add
        return True

    # also accumulate rewards here
    def process_block(self, block_to_process, log_files_folder_path, conn, conn_cursor, when_resync=False):
        # collect usable updated params, malicious nodes identification, get rewards and do local udpates
        processing_time = time.time()
        if not self.online_switcher():
            print(f"{self.role} {self.idx} goes offline when processing the added block. Model not updated and rewards information not upgraded. Outdated information may be obtained by this node if it never resyncs to a different chain.") # may need to set up a flag indicating if a block has been processed
        if block_to_process:
            mined_by = block_to_process.return_mined_by()
            if mined_by in self.black_list:
                # in this system black list is also consistent across devices as it is calculated based on the information on chain, but individual device can decide its own validation/verification mechanisms and has its own 
                print(f"The added block is mined by miner {block_to_process.return_mined_by()}, which is in this device's black list. Block will not be processed.")
            else:
                # process validator sig valid transactions
                # used to count positive and negative transactions worker by worker, select the transaction to do global update and identify potential malicious worker
                self_rewards_accumulator = 0
                valid_transactions_records_by_worker = {}
                valid_validator_sig_worker_transacitons_in_block = block_to_process.return_transactions()['valid_validator_sig_transacitons']
                comm_round = block_to_process.return_block_idx()
                self.active_worker_record_by_round[comm_round] = set()
                for valid_validator_sig_worker_transaciton in valid_validator_sig_worker_transacitons_in_block:
                    # verify miner's signature(miner does not get reward for receiving and aggregating)
                    if self.verify_miner_transaction_by_signature(valid_validator_sig_worker_transaciton, mined_by):
                        worker_device_idx = valid_validator_sig_worker_transaciton['worker_device_idx']
                        self.active_worker_record_by_round[comm_round].add(worker_device_idx)
                        if not worker_device_idx in valid_transactions_records_by_worker.keys():
                            valid_transactions_records_by_worker[worker_device_idx] = {}
                            valid_transactions_records_by_worker[worker_device_idx]['positive_epochs'] = set()
                            valid_transactions_records_by_worker[worker_device_idx]['negative_epochs'] = set()
                            valid_transactions_records_by_worker[worker_device_idx]['all_valid_epochs'] = set()
                            valid_transactions_records_by_worker[worker_device_idx]['finally_used_params'] = None
                        # epoch of this worker's local update
                        local_epoch_seq = valid_validator_sig_worker_transaciton['local_total_accumulated_epochs_this_round']
                        positive_direction_validators = valid_validator_sig_worker_transaciton['positive_direction_validators']
                        negative_direction_validators = valid_validator_sig_worker_transaciton['negative_direction_validators']
                        if len(positive_direction_validators) >= len(negative_direction_validators):
                            # worker transaction can be used
                            valid_transactions_records_by_worker[worker_device_idx]['positive_epochs'].add(local_epoch_seq)
                            valid_transactions_records_by_worker[worker_device_idx]['all_valid_epochs'].add(local_epoch_seq)
                            # see if this is the latest epoch from this worker
                            if local_epoch_seq == max(valid_transactions_records_by_worker[worker_device_idx]['all_valid_epochs']):
                                valid_transactions_records_by_worker[worker_device_idx]['finally_used_params'] = valid_validator_sig_worker_transaciton['local_updates_params']
                            # give rewards to this worker
                            if self.idx == worker_device_idx:
                                self_rewards_accumulator += valid_validator_sig_worker_transaciton['local_updates_rewards']
                        else:
                            if self.malicious_updates_discount:
                                # worker transaction voted negative and has to be applied for a discount
                                valid_transactions_records_by_worker[worker_device_idx]['negative_epochs'].add(local_epoch_seq)
                                valid_transactions_records_by_worker[worker_device_idx]['all_valid_epochs'].add(local_epoch_seq)
                                # see if this is the latest epoch from this worker
                                if local_epoch_seq == max(valid_transactions_records_by_worker[worker_device_idx]['all_valid_epochs']):
                                    # apply discount
                                    discounted_valid_validator_sig_worker_transaciton_local_updates_params = copy.deepcopy(valid_validator_sig_worker_transaciton['local_updates_params'])
                                    for var in discounted_valid_validator_sig_worker_transaciton_local_updates_params:
                                        discounted_valid_validator_sig_worker_transaciton_local_updates_params[var] *= self.malicious_updates_discount
                                    valid_transactions_records_by_worker[worker_device_idx]['finally_used_params'] = discounted_valid_validator_sig_worker_transaciton_local_updates_params
                                # worker receive discounted rewards for negative update
                                if self.idx == worker_device_idx:
                                    self_rewards_accumulator += valid_validator_sig_worker_transaciton['local_updates_rewards'] * self.malicious_updates_discount
                            else:
                                # discount specified as 0, worker transaction voted negative and cannot be used
                                valid_transactions_records_by_worker[worker_device_idx]['negative_epochs'].add(local_epoch_seq)
                                # worker does not receive rewards for negative update
                        # give rewards to validators and the miner in this transaction
                        for validator_record in positive_direction_validators + negative_direction_validators:
                            if self.idx == validator_record['validator']:
                                self_rewards_accumulator += validator_record['validation_rewards']
                            if self.idx == validator_record['miner_device_idx']:
                                self_rewards_accumulator += validator_record['miner_rewards_for_this_tx']
                    else:
                        print(f"one validator transaction miner sig found invalid in this block. {self.idx} will drop this block and roll back rewards information")
                        return
                
                # identify potentially malicious worker
                self.untrustworthy_workers_record_by_comm_round[comm_round] = set()
                for worker_idx, local_updates_direction_records in valid_transactions_records_by_worker.items():
                    if len(local_updates_direction_records['negative_epochs']) >  len(local_updates_direction_records['positive_epochs']):   #这里需要改
                        self.untrustworthy_workers_record_by_comm_round[comm_round].add(worker_idx)
                        kick_out_accumulator = 1

                        # check previous rounds
                        for comm_round_to_check in range(comm_round - self.knock_out_rounds + 1, comm_round):
                            if comm_round_to_check in self.untrustworthy_workers_record_by_comm_round.keys():
                                if worker_idx in self.untrustworthy_workers_record_by_comm_round[comm_round_to_check]:
                                    kick_out_accumulator += 1
                        if kick_out_accumulator == self.knock_out_rounds:
                            # kick out
                            self.black_list.add(worker_idx)
                            # is it right?
                            if when_resync:
                                msg_end = " when resyncing!\n"
                            else:
                                msg_end = "!\n"
                            if self.devices_dict[worker_idx].return_is_malicious():
                                msg = f"{self.idx} has successfully identified a malicious worker device {worker_idx} in comm_round {comm_round}{msg_end}"
                                with open(f"{log_files_folder_path}/correctly_kicked_workers.txt", 'a') as file:
                                    file.write(msg)
                                conn_cursor.execute("INSERT INTO malicious_workers_log VALUES (?, ?, ?, ?, ?, ?)", (worker_idx, 1, self.idx, "", comm_round, when_resync))
                                conn.commit()
                            else:
                                msg = f"WARNING: {self.idx} has mistakenly regard {worker_idx} as a malicious worker device in comm_round {comm_round}{msg_end}"
                                with open(f"{log_files_folder_path}/mistakenly_kicked_workers.txt", 'a') as file:
                                    file.write(msg)
                                conn_cursor.execute("INSERT INTO malicious_workers_log VALUES (?, ?, ?, ?, ?, ?)", (worker_idx, 0, "", self.idx, comm_round, when_resync))
                                conn.commit()
                            print(msg)
                           
                            # cont = print("Press ENTER to continue")
                
                # identify potentially compromised validator
                self.untrustworthy_validators_record_by_comm_round[comm_round] = set()
                invalid_validator_sig_worker_transacitons_in_block = block_to_process.return_transactions()['invalid_validator_sig_transacitons']
                for invalid_validator_sig_worker_transaciton in invalid_validator_sig_worker_transacitons_in_block:
                    if self.verify_miner_transaction_by_signature(invalid_validator_sig_worker_transaciton, mined_by):
                        validator_device_idx = invalid_validator_sig_worker_transaciton['validator']
                        self.untrustworthy_validators_record_by_comm_round[comm_round].add(validator_device_idx)
                        kick_out_accumulator = 1
                        # check previous rounds
                        for comm_round_to_check in range(comm_round - self.knock_out_rounds + 1, comm_round):
                            if comm_round_to_check in self.untrustworthy_validators_record_by_comm_round.keys():
                                if validator_device_idx in self.untrustworthy_validators_record_by_comm_round[comm_round_to_check]:
                                    kick_out_accumulator += 1
                        if kick_out_accumulator == self.knock_out_rounds:
                            # kick out
                            self.black_list.add(validator_device_idx)
                            print(f"{validator_device_idx} has been regarded as a compromised validator by {self.idx} in {comm_round}.")
                            # actually, we did not let validator do malicious thing if is_malicious=1 is set to this device. In the submission of 2020/10, we only focus on catching malicious worker
                            # is it right?
                            # if when_resync:
                            #	 msg_end = " when resyncing!\n"
                            # else:
                            #	 msg_end = "!\n"
                            # if self.devices_dict[validator_device_idx].return_is_malicious():
                            #	 msg = f"{self.idx} has successfully identified a compromised validator device {validator_device_idx} in comm_round {comm_round}{msg_end}"
                            #	 with open(f"{log_files_folder_path}/correctly_kicked_validators.txt", 'a') as file:
                            #		 file.write(msg)
                            # else:
                            #	 msg = f"WARNING: {self.idx} has mistakenly regard {validator_device_idx} as a compromised validator device in comm_round {comm_round}{msg_end}"
                            #	 with open(f"{log_files_folder_path}/mistakenly_kicked_validators.txt", 'a') as file:
                            #		 file.write(msg)
                            # print(msg)
                            # cont = print("Press ENTER to continue")
                    else:
                        print(f"one validator transaction miner sig found invalid in this block. {self.idx} will drop this block and roll back rewards information")
                        return
                    # give rewards to the miner in this transaction
                    if self.idx == invalid_validator_sig_worker_transaciton['miner_device_idx']:
                        self_rewards_accumulator += invalid_validator_sig_worker_transaciton['miner_rewards_for_this_tx']
                # miner gets mining rewards
                if self.idx == mined_by:
                    self_rewards_accumulator += block_to_process.return_mining_rewards()
                # set received rewards this round based on info from this block
                self.receive_rewards(self_rewards_accumulator)
                print(f"{self.role} {self.idx} has received total {self_rewards_accumulator} rewards for this comm round.")
                # collect usable worker updates and do global updates
                finally_used_local_params = []
                # record True Positive, False Positive, True Negative and False Negative for identified workers ****************需要改********************************************************************************************
                TP, FP, TN, FN = 0, 0, 0, 0
                for worker_device_idx, local_params_record in valid_transactions_records_by_worker.items():
                    is_worker_malicious = self.devices_dict[worker_device_idx].return_is_malicious()
                    if local_params_record['finally_used_params']:
                        # identified as benigh worker
                        finally_used_local_params.append((worker_device_idx, local_params_record['finally_used_params'])) # could be None
                        if not is_worker_malicious:
                            TP += 1
                        else:
                            FP += 1
                    else:
                        # identified as malicious worker
                        if is_worker_malicious:
                            TN += 1
                        else:
                            FN += 1
                if self.online_switcher():
                    self.global_update(finally_used_local_params)
                else:
                    print(f"Unfortunately, {self.role} {self.idx} goes offline when it's doing global_updates.")
        
        malicious_worker_validation_log_path = f"{log_files_folder_path}/comm_{comm_round}/malicious_worker_validation_log.txt"
        if not os.path.exists(malicious_worker_validation_log_path):
            with open(malicious_worker_validation_log_path, 'w') as file:
                accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN) else 0
                precision = TP / (TP + FP) if TP else 0
                recall = TP / (TP + FN) if TP else 0
                f1 = precision * recall / (precision + recall) if precision * recall else 0
                file.write(f"In comm_{comm_round} of validating workers, TP = {TP}, FP = {FP}, TN = {TN}, FN = {FN}. \
                        \nAccuracy = {accuracy}, Precision = {precision}, Recall = {recall}, F1 Score = {f1}")
        processing_time = (time.time() - processing_time)/self.computation_power
        return processing_time

    def add_to_round_end_time(self, time_to_add):
        self.round_end_time += time_to_add
    

    def other_tasks_at_the_end_of_comm_round(self, this_comm_round, log_files_folder_path):
        self.kick_out_slow_or_lazy_workers(this_comm_round, log_files_folder_path)

    def kick_out_slow_or_lazy_workers(self, this_comm_round, log_files_folder_path):
        for device in self.peer_list:
            if device.return_role() == 'worker':
                if this_comm_round in self.active_worker_record_by_round.keys():
                    if not device.return_idx() in self.active_worker_record_by_round[this_comm_round]:
                        not_active_accumulator = 1
                        # check if not active for the past (lazy_worker_knock_out_rounds - 1) rounds
                        for comm_round_to_check in range(this_comm_round - self.lazy_worker_knock_out_rounds + 1, this_comm_round):
                            if comm_round_to_check in self.active_worker_record_by_round.keys():
                                if not device.return_idx() in self.active_worker_record_by_round[comm_round_to_check]:
                                    not_active_accumulator += 1
                        if not_active_accumulator == self.lazy_worker_knock_out_rounds:
                            # kick out
                            self.black_list.add(device.return_idx())
                            msg = f"worker {device.return_idx()} has been regarded as a lazy worker by {self.idx} in comm_round {this_comm_round}.\n"
                            with open(f"{log_files_folder_path}/kicked_lazy_workers.txt", 'a') as file:
                                file.write(msg)
                else:
                    # this may happen when a device is put into black list by every worker in a certain comm round
                    pass

    def update_model_after_chain_resync(self, log_files_folder_path, conn, conn_cursor):
        # reset global params to the initial weights of the net
        self.global_parameters = copy.deepcopy(self.initial_net_parameters)
        # in future version, develop efficient updating algorithm based on chain difference
        for block in self.return_blockchain_object().return_chain_structure():
            self.process_block(block, log_files_folder_path, conn, conn_cursor, when_resync=True)

    def return_pow_difficulty(self):
        return self.pow_difficulty

    def register_in_the_network(self, check_online=False):
        if self.aio:
            self.add_peers(set(self.devices_dict.values()))
        else:
            potential_registrars = set(self.devices_dict.values())
            # it cannot register with itself
            potential_registrars.discard(self)		
            # pick a registrar
            registrar = random.sample(potential_registrars, 1)[0]
            if check_online:
                if not registrar.is_online():
                    online_registrars = set()
                    for registrar in potential_registrars:
                        if registrar.is_online():
                            online_registrars.add(registrar)
                    if not online_registrars:
                        return False
                    registrar = random.sample(online_registrars, 1)[0]
            # registrant add registrar to its peer list
            self.add_peers(registrar)
            # this device sucks in registrar's peer list
            self.add_peers(registrar.return_peers())
            # registrar adds registrant(must in this order, or registrant will add itself from registrar's peer list)
            registrar.add_peers(self)
            return True
            
    ''' Worker '''
    #**************************************************************************************************************************************************************************************************************
    def malicious_worker_add_noise_to_weights(self, m):
        with torch.no_grad():
            if hasattr(m, 'weight'):
                noise = self.noise_variance * torch.randn(m.weight.size())
                variance_of_noise = torch.var(noise)
                m.weight.add_(noise.to(self.dev))
                self.variance_of_noises.append(float(variance_of_noise))

    # TODO change to computation power
    # *******************************************************************************
    def worker_local_update(self, rewards, log_files_folder_path_comm_round, comm_round, local_epochs=1):
        #'logs/11172024_134521/comm_1'
        #rewards = 1
        #comm_round = 1
        #local_epochs=1
        def evals(model, data_loader, epoch,metric, config, clean_data, mode='Test'):  # 验证和测试方法
            # setup_seed(3407)

            y_pred, y_true, time_lst = [], [], []
            metrics_future = Metric(T_p=config.model.T_p)
            metrics_history = Metric(T_p=config.model.T_h)
            model.eval()

            samples, targets = [], []
            for i, batch in enumerate(data_loader):
                # 在验证集上,每个batch是个list,带有4个tensor,future,history,pow_w,pow_d
                # (64,6,7,1),(64,12,7,1),(64,12),(64,12)
                if i > 0 and config.is_test: break  # 如果is_test=True直接break
                time_start = timer()

                future, history, pos_w, pos_d = to_device(batch,
                                                          config.device)  # target:(B,T,V,1), history:(B,T,V,1), pos_w: (B,1), pos_d:(B,T,1)
                # (64,6,7,1),(64,12,7,1),(64,12),(64,12)

                x = torch.cat((history, future), dim=1).to(config.device)  # in cpu (B, T, V, F), T =  T_h + T_p

                x_masked = torch.cat((history, torch.zeros_like(future)), dim=1).to(config.device)  # (B, T, V, F)
                targets.append(x.cpu())
                x = x.transpose(1, 3)  # (B, F, V, T),  #(64,1,7,18)
                x_masked = x_masked.transpose(1, 3)  # (B, F, V, T)  #(64,1,7,18)

                # n_samples = 1 if mode == 'Val' else config.n_samples # mode == 'Val'时 n_samples = 1, 该方法默认mode=Test,也可用下行代码,在main方法中mode=Val
                n_samples = config.n_samples

                # 下方x_hat即为mask之后的生成样本,每个batch都生成n_samples个样本
                x_hat = model((x_masked, pos_w, pos_d), n_samples)  # (B, n_samples, F, V, T),(64,100,1,7,18)


                samples.append(x_hat.transpose(2, 4).cpu())  # samples是个List, 第一个样本(64,100,18,7,1)

                if x_hat.shape[-1] != (config.model.T_h + config.model.T_p): x_hat = x_hat.transpose(2, 4)
                # assert x.shape == x_hat.shape, f"shape of x ({x.shape}) does not equal to shape of x_hat ({x_hat.shape})"

                time_lst.append((timer() - time_start))
                x, x_hat = clean_data.reverse_normalization(x), clean_data.reverse_normalization(
                    x_hat)  # x:(64,1,7,24) , x_hat:(64,100,1,7,24),注意到最后一个batch时候，可能不是batch_size的整数
                x_hat = x_hat.detach()
                f_x, f_x_hat = x[:, :, :, -config.model.T_p:], x_hat[:, :, :, :, -config.model.T_p:]  # future
                # f_x :(64,1,7,12), f_x_hat:(64,100,1,7,12),最后一个维度，从倒数第T_p个开始取，结果即为预测结果

                _y_true_ = f_x.transpose(1, 3).cpu().numpy()  # y_true: (B, T_p, V, D),类型ndarray,(64,12,7,1)
                _y_pred_ = f_x_hat.transpose(2, 4).cpu().numpy()  # y_pred: (B, n_samples, T_p, V, D), (64,100,12,7,1)
                # ***********************注意上行代码：每个batch都生成一个tensor，每个tensor带有的真实样本由n_samples决定
                _y_pred_ = np.clip(_y_pred_, 0, np.inf)  # 截断
                metrics_future.update_metrics(_y_true_, _y_pred_)  # metrics_future是个metric类，更新指标信息

                y_pred.append(
                    _y_pred_)  # 是一个list,每一个batch生成一个tensor,(64,100,12,7,1),注意最后一个到batch的时候，可能无法被batch_size整除，出现(28,1,12,170,1)
                y_true.append(_y_true_)  # (64,12,7,1)

                h_x, h_x_hat = x[:, :, :, :config.model.T_h], x_hat[:, :, :, :, :config.model.T_h]  # 历史结果，最后一个维度从0取到T_h
                _y_true_ = h_x.transpose(1, 3).cpu().numpy()  # y_true: (B, T_p, V, D)
                _y_pred_ = h_x_hat.transpose(2, 4).cpu().numpy()
                _y_pred_ = np.clip(_y_pred_, 0, np.inf)
                metrics_history.update_metrics(_y_true_, _y_pred_)

            # ***********************此处结束循环************************************************
            y_true = np.concatenate(y_true,
                                    axis=0)  # ndarray,(3548,12,170,1),再次提醒，第一个维度是batch,每个batch有64个样本，对于每一个样本都有n_samples个新样本生成,注意最后一个batch整除问题
            y_pred = np.concatenate(y_pred, axis=0)  # ndarray,(3548,1,12,170,1)

            time_cost = np.sum(time_lst)  # 总时间
            # metric.update_metrics(y_true, y_pred) #计算全部样本的评价指标
            # metric.update_best_metrics(epoch=epoch) #记录最优指标的epoch
            metric.metrics['time'] = time_cost
            # np.save(r"C:\Users\75102\Desktop\第三篇\实验数据\dataset2_y_true_eval_100epoch_node5_node9.npy", y_true)
            # np.save(r"C:\Users\75102\Desktop\第三篇\实验数据\dataset2_y_pred_eval_100epoch_node4_node9.npy", y_pred)

            np.save(r"C:\Users\75102\Desktop\第四篇\实验\dataset1_pv_tru.npy", y_true)
            np.save(r"C:\Users\75102\Desktop\第四篇\实验\dataset1_pv_pre.npy", y_pred)

            return model , metrics_future.metrics['crps'] , metric.metrics['time']

            # ****************************************在main方法的eval中，如果参数mode为测试模式，保存结果到文件中**********************************************
            # if mode == 'Test':
            #     samples = torch.cat(samples, dim=0)[:50] #samples是个List,带有多个 (64,1,24,170,1)的tensor,   56个样本，55*64+28=3548, 只取到前50个tensor
            #     targets = torch.cat(targets, dim=0)[:50] #targets是个List,带有多个 (64,24,170,1)的tensor
            #     observed_flag = torch.ones_like(targets) #(B, T, V, F)
            #     evaluate_flag = observed_flag
            #     evaluate_flag[:, -config.model.T_p:, :, :] = 1
            #     import pickle
            #     with open (config.forecast_path, 'wb') as f:
            #         pickle.dump([samples, targets, observed_flag, evaluate_flag], f)
            #
            #     message = f"predict_path = '{config.forecast_path}'"
            #     config.logger.message_buffer += f"{message}\n"
            #     config.logger.write_message_buffer()
            # #****************************************************************************************************************
            #
            #
            # if config.nni: nni.report_intermediate_result(metric.metrics['mae']) #监控
            #
            # # log of performance in future prediction
            # if metric.best_metrics['epoch'] == epoch:
            #     message = f" |[{metric.metrics['mae']:<7.2f}{metric.metrics['rmse']:<7.2f}]" #future上的mae和rmse表现
            # else:
            #     message = f" | {metric.metrics['mae']:<7.2f}{metric.metrics['rmse']:<7.2f}"
            # print(message, end='', flush=False)
            # config.logger.message_buffer += message
            #
            # # log of performance in historical prediction
            # message = f" | {metrics_history.metrics['mae']:<7.2f}{metrics_history.metrics['rmse']:<7.2f}{time_cost:<5.2f}s"
            # print(message, end='\n', flush=False)
            # config.logger.message_buffer += f"{message}\n"
            #
            # # write log message buffer
            # config.logger.write_message_buffer()
            #
            # torch.cuda.empty_cache() #清除缓存
            # return metric



        print(f"Worker {self.idx} is doing local_update with computation power {self.computation_power} and link speed {round(self.link_speed,3)} bytes/s")
        self.net.load_state_dict(self.global_parameters, strict=True)   #记录参数
        self.local_update_time = time.time()
        # local worker update by specified epochs
        # usually, if validator acception time is specified, local_epochs should be 1
        # logging maliciousness
        is_malicious_node = "M" if self.return_is_malicious() else "B"
        self.local_updates_rewards_per_transaction = 0


        model = self.net  # DiffSTG类
        model = model.to(self.config.device)  # cuda

        config = self.config

        config.PATH_MOD = ws + log_files_folder_path_comm_round + '/output/model/'
        config.PATH_LOG = ws + log_files_folder_path_comm_round +'/output/log/'
        config.PATH_FORECAST = ws + log_files_folder_path_comm_round + '/output/forecast/'

        if not os.path.exists(config.PATH_MOD):
        	os.makedirs(config.PATH_MOD)
        if not os.path.exists(config.PATH_LOG):
        	os.makedirs(config.PATH_LOG)
        if not os.path.exists(config.PATH_FORECAST):
        	os.makedirs(config.PATH_FORECAST)




        # config.trial_name = '+'.join([f"{v}" for k, v in
                                      # params.items()])  # trial_name是实验结果的文件名,'UGnet+12+20+quad+0.1+10+ddpm+12+8+True+PEMS08+0.0+False+False+0.002+8'
        # config.log_path = f"{config.PATH_LOG}/{config.trial_name}.log"  # log_path是实验结果的路径,后缀log
        config.trial_name = log_files_folder_path_comm_round
        config.log_path = f"{config.PATH_LOG}/{config.trial_name}.log"

        # pprint(config)  # pprint打印字典
        dir_check(config.log_path)  # 检查路径是否合法
        config.logger.open(config.log_path, mode="w")  # logger是在common_utils里的类，config.log_path=地址.log
        # log parameters
        config.logger.write(config.__str__() + '\n', is_terminal=False)






        # Create optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

        metrics_val = Metric(T_p=config.model.T_h + config.model.T_p)  # 记录MAE,MAPE等指标,Tp=18

        # 模型路径
        model_path = config.PATH_MOD  + model.model_file_name()  # 'E:\\DiffSTG-main/output/model/UGnet+12+20+quad+0.1+10+ddpm+12+8+True+PEMS08+0.0+False+False+0.002+8N-20+T_h-12+T_p-12+epsilon_theta-UGnet.dm4stg'
        config.model_path = model_path  # 模型路劲
        config.logger.write(f"model path:{model_path}\n", is_terminal=False)
        print('model_path:', model_path)
        dir_check(model_path)

        # 预测结果路径
        config.forecast_path = forecast_path = config.PATH_FORECAST + config.trial_name + '.pkl'  # 'E:\\DiffSTG-main/output/forecast/UGnet+12+20+quad+0.1+10+ddpm+12+8+True+PEMS08+0.0+False+False+0.002+8.pkl'
        config.logger.write(f"forecast_path:{model_path}\n", is_terminal=False)
        print('forecast_path:', forecast_path)
        dir_check(forecast_path)

        # log model architecture
        print(model)
        config.logger.write(model.__str__())

        # log training process
        config.logger.write(f'Num_of_parameters:{sum([p.numel() for p in model.parameters()])}\n', is_terminal=True)
        message = "      |---Train--- |---Val Future-- -|-----Val History----|\n"
        config.logger.write(message, is_terminal=True)

        message = "Epoch | Loss  Time | MAE     RMSE    |  MAE    RMSE   Time|\n"  # f"{'Type':^5}{'Epoch':^5} | {'MAE':^7}{'RMSE':^7}{'MAPE':^7}
        config.logger.write(message, is_terminal=True)




        # for epoch in range(local_epochs):   #*******************************************************************需要改*******************************************************************************
        #     for data, label in self.train_dl:
        #         data, label = data.to(self.dev), label.to(self.dev)  #data: (10,784)   label:(10,)
        #         preds = self.net(data)   #preds:tensor (10,10)
        #         loss = self.loss_func(preds, label)
        #         loss.backward()
        #         self.opti.step()
        #         self.opti.zero_grad()

        for epoch in range(config.epoch):
            # if not params['is_train']: break  # 如果is_train为False，break
            # if epoch > 1 and config.is_test: break  # epoch大于1且is_test为true,break

            n, avg_loss, time_lst = 0, 0, []  # 例如第一个batch后,avg_loss=10.38985,n=1,time_lst=[103.4]
            # train diffusion model
            for i, batch in enumerate(self.train_dl):
                if i > 3 and config.is_test: break  # ?
                time_start = timer()
                future, history, pos_w, pos_d = batch  # future:(B, T_p, V, F), history: (B, T_h, V, F)
                # batch是一个list,带有4个tensor,例如batch size设置为8,则如下张量维度
                # future:(B, T_p, V, F), history: (B, T_h, V, F);
                # (8,6,7,1),((8,12,7,1),(8,12),(8,12)

                # get x0
                x = torch.cat((history, future), dim=1).to(config.device)  # (B, T, V, F)
                # (8,18,7,1)

                # get x0_masked
                mask = torch.randint_like(history, low=0, high=100) < int(
                    config.mask_ratio * 100)  # mask the history in a ratio with mask_ratio  (8,12,170,1)
                history[mask] = 0
                x_masked = torch.cat((history, torch.zeros_like(future)), dim=1).to(config.device)  # (B, T, V, F)
                # (8,18,7,1)

                # reshape
                x = x.transpose(1, 3)  # (B, F, V, T) (8,1,7,18)
                x_masked = x_masked.transpose(1, 3)  # (B, F, V, T) (8,1,170,18)

                # loss calculate
                loss = 10 * model.loss(x, (x_masked, pos_w, pos_d))  # loss是个tensor

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # calculate the moving average training loss
                n += 1  # 第几个batch
                avg_loss = avg_loss * (n - 1) / n + loss.item() / n  # 平均损失

                time_lst.append((timer() - time_start))  # 计算batch时间
                message = f"{i / len(self.train_dl) + epoch:6.1f}| {avg_loss:0.3f} {np.sum(time_lst):.1f}s"  # 训练进度|平均损失|总计算时间
                print('\r' + message, end='', flush=True)

            config.logger.message_buffer += message  # message= '   1.0| 2.713 112.4s'


            if epoch >= config.start_epoch:  # 在训练结束后，在验证集上进行验证,start_epoch是开始进行验证的epoch索引

                # *******************************************在训练完后进行验证和测试*******************************************************************

                # 下行代码重要，在参数mode=Val时为验证方法，mode=Test时为测试方法，在测试方法下生成新样本
                worker_model , crps , worker_time = evals(model, self.test_dl, epoch, metrics_val, config, self.clean_data, mode='Val')



            self.local_updates_rewards_per_transaction += rewards * (avg_loss)


            # record accuracies to find good -vh
            with open(f"{log_files_folder_path_comm_round}/worker_{self.idx}_{is_malicious_node}_local_updating_accuracies_comm_{comm_round}.txt", "a") as file:
                file.write(f"{self.return_idx()} epoch_{epoch+1} {self.return_role()} {is_malicious_node}: {crps}\n")
            self.local_total_epoch += 1






























        # local update done , 不用管
        try:
            self.local_update_time = (time.time() - self.local_update_time)/self.computation_power
        except:
            self.local_update_time = float('inf')
        if self.is_malicious:
            self.net.apply(self.malicious_worker_add_noise_to_weights)
            print(f"malicious worker {self.idx} has added noise to its local updated weights before transmitting")
            with open(f"{log_files_folder_path_comm_round}/comm_{comm_round}_variance_of_noises.txt", "a") as file:
                file.write(f"{self.return_idx()} {self.return_role()} {is_malicious_node} noise variances: {self.variance_of_noises}\n")



        # record accuracies to find good -vh   不用管
        with open(f"{log_files_folder_path_comm_round}/worker_final_local_accuracies_comm_{comm_round}.txt", "a") as file:
            file.write(f"{self.return_idx()} {self.return_role()} {is_malicious_node}: {crps}\n")
        print(f"Done {local_epochs} epoch(s) and total {self.local_total_epoch} epochs")
        self.local_train_parameters = self.net.state_dict()
        return  worker_model , crps , worker_time

    # used to simulate time waste when worker goes offline during transmission to validator
    def waste_one_epoch_local_update_time(self, opti):
        if self.computation_power == 0:
            return float('inf'), None
        else:
            validation_net = copy.deepcopy(self.net)
            currently_used_lr = 0.01
            for param_group in self.opti.param_groups:
                currently_used_lr = param_group['lr']
            # by default use SGD. Did not implement others
            if opti == 'SGD':
                validation_opti = optim.SGD(validation_net.parameters(), lr=currently_used_lr)
            local_update_time = time.time()
            for data, label in self.train_dl:
                data, label = data.to(self.dev), label.to(self.dev)
                preds = validation_net(data)
                loss = self.loss_func(preds, label)
                loss.backward()
                validation_opti.step()
                validation_opti.zero_grad()
            return (time.time() - local_update_time)/self.computation_power, validation_net.state_dict()

    def set_accuracy_this_round(self, accuracy):
        self.accuracy_this_round = accuracy

    def return_accuracy_this_round(self):
        return self.accuracy_this_round

    def return_link_speed(self):
        return self.link_speed

    def return_local_updates_and_signature(self, comm_round):
        # local_total_accumulated_epochs_this_round also stands for the lastest_epoch_seq for this transaction(local params are calculated after this amount of local epochs in this round)
        # last_local_iteration(s)_spent_time may be recorded to determine calculating time? But what if nodes do not wish to disclose its computation power
        local_updates_dict = {'worker_device_idx': self.idx, 'in_round_number': comm_round, "local_updates_params": copy.deepcopy(self.local_train_parameters), "local_updates_rewards": self.local_updates_rewards_per_transaction, "local_iteration(s)_spent_time": self.local_update_time, "local_total_accumulated_epochs_this_round": self.local_total_epoch, "worker_rsa_pub_key": self.return_rsa_pub_key()}
        local_updates_dict["worker_signature"] = self.sign_msg(sorted(local_updates_dict.items()))
        return local_updates_dict

    def worker_reset_vars_for_new_round(self):
        self.received_block_from_miner = None
        self.accuracy_this_round = float('-inf')
        self.local_updates_rewards_per_transaction = 0
        self.has_added_block = False
        self.the_added_block = None
        self.worker_associated_validator = None
        self.worker_associated_miner = None
        self.local_update_time = None
        self.local_total_epoch = 0
        self.variance_of_noises.clear()
        self.round_end_time = 0

    def receive_block_from_miner(self, received_block, source_miner):
        if not (received_block.return_mined_by() in self.black_list or source_miner in self.black_list):
            self.received_block_from_miner = copy.deepcopy(received_block)
            print(f"{self.role} {self.idx} has received a new block from {source_miner} mined by {received_block.return_mined_by()}.")
        else:
            print(f"Either the block sending miner {source_miner} or the miner {received_block.return_mined_by()} mined this block is in worker {self.idx}'s black list. Block is not accepted.")
            

    def toss_received_block(self):
        self.received_block_from_miner = None

    def return_received_block_from_miner(self):
        return self.received_block_from_miner
    
    def validate_model_weights(self, weights_to_eval=None):
        #***************************************************************************************************************需要改*************************************************************************************************
        with torch.no_grad():
            if weights_to_eval:
                self.net.load_state_dict(weights_to_eval, strict=True)
            else:
                self.net.load_state_dict(self.global_parameters, strict=True)
            sum_accu = 0
            num = 0
            for data, label in self.test_dl:   #需要改的地方
                data, label = data.to(self.dev), label.to(self.dev)
                preds = self.net(data)
                preds = torch.argmax(preds, dim=1)
                sum_accu += (preds == label).float().mean()
                num += 1
                
            return sum_accu / num
#上面方法return的是平均精度

    def global_update(self, local_update_params_potentially_to_be_used):
        # filter local_params
        local_params_by_benign_workers = []
        for (worker_device_idx, local_params) in local_update_params_potentially_to_be_used:
            if not worker_device_idx in self.black_list:
                local_params_by_benign_workers.append(local_params)
            else:
                print(f"global update skipped for a worker {worker_device_idx} in {self.idx}'s black list")
        if local_params_by_benign_workers:
            # avg the gradients
            sum_parameters = None
            for local_updates_params in local_params_by_benign_workers:
                if sum_parameters is None:
                    sum_parameters = copy.deepcopy(local_updates_params)
                else:
                    for var in sum_parameters:
                        sum_parameters[var] += local_updates_params[var]
            # number of finally filtered workers' updates
            num_participants = len(local_params_by_benign_workers)
            for var in self.global_parameters:
                self.global_parameters[var] = (sum_parameters[var] / num_participants)
            print(f"global updates done by {self.idx}")
        else:
            print(f"There are no available local params for {self.idx} to perform global updates in this comm round.")
        
        
        
    ''' miner '''

    def request_to_download(self, block_to_download, requesting_time_point):
        print(f"miner {self.idx} is requesting its associated devices to download the block it just added to its chain")
        devices_in_association = self.miner_associated_validator_set.union(self.miner_associated_worker_set)
        for device in devices_in_association:
            # theoratically, one device is associated to a specific miner, so we don't have a miner_block_arrival_queue here
            if self.online_switcher() and device.online_switcher():
                miner_link_speed = self.return_link_speed()
                device_link_speed = device.return_link_speed()
                lower_link_speed = device_link_speed if device_link_speed < miner_link_speed else miner_link_speed
                transmission_delay = getsizeof(str(block_to_download.__dict__))/lower_link_speed
                verified_block, verification_time = device.verify_block(block_to_download, block_to_download.return_mined_by())
                if verified_block:
                    # forgot to check for maliciousness of the block miner
                    device.add_block(verified_block)
                device.add_to_round_end_time(requesting_time_point + transmission_delay + verification_time)
            else:
                print(f"Unfortunately, either miner {self.idx} or {device.return_idx()} goes offline while processing this request-to-download block.")

    def propagated_the_block(self, propagating_time_point, block_to_propagate):
        for peer in self.peer_list:
            if peer.is_online():
                if peer.return_role() == "miner":
                    if not peer.return_idx() in self.black_list:
                        print(f"{self.role} {self.idx} is propagating its mined block to {peer.return_role()} {peer.return_idx()}.")
                        if peer.online_switcher():
                            peer.accept_the_propagated_block(self, self.block_generation_time_point, block_to_propagate)
                    else:
                        print(f"Destination miner {peer.return_idx()} is in {self.role} {self.idx}'s black_list. Propagating skipped for this dest miner.")
   
    def accept_the_propagated_block(self, source_miner, source_miner_propagating_time_point, propagated_block):
        if not source_miner.return_idx() in self.black_list:
            source_miner_link_speed = source_miner.return_link_speed()
            this_miner_link_speed = self.link_speed
            lower_link_speed = this_miner_link_speed if this_miner_link_speed < source_miner_link_speed else source_miner_link_speed
            transmission_delay = getsizeof(str(propagated_block.__dict__))/lower_link_speed
            self.unordered_propagated_block_processing_queue[source_miner_propagating_time_point + transmission_delay] = propagated_block
            print(f"{self.role} {self.idx} has accepted accepted a propagated block from miner {source_miner.return_idx()}")
        else:
            print(f"Source miner {source_miner.return_role()} {source_miner.return_idx()} is in {self.role} {self.idx}'s black list. Propagated block not accepted.")

    def add_propagated_block_to_processing_queue(self, arrival_time, propagated_block):
        self.unordered_propagated_block_processing_queue[arrival_time] = propagated_block
    
    def return_unordered_propagated_block_processing_queue(self):
        return self.unordered_propagated_block_processing_queue
    
    def return_associated_validators(self):
        return self.miner_associated_validator_set

    def return_miner_acception_wait_time(self):
        return self.miner_acception_wait_time

    def return_miner_accepted_transactions_size_limit(self):
        return self.miner_accepted_transactions_size_limit

    def return_miners_eligible_to_continue(self):
        miners_set = set()
        for peer in self.peer_list:
            if peer.return_role() == 'miner':
                miners_set.add(peer)
        miners_set.add(self)
        return miners_set

    def return_accepted_broadcasted_transactions(self):
        return self.broadcasted_transactions

    def verify_validator_transaction(self, transaction_to_verify):
        if self.computation_power == 0:
            print(f"miner {self.idx} has computation power 0 and will not be able to verify this transaction in time")
            return False, None
        else:
            transaction_validator_idx = transaction_to_verify['validation_done_by']
            if transaction_validator_idx in self.black_list:
                print(f"{transaction_validator_idx} is in miner's blacklist. Trasaction won't get verified.")
                return False, None
            verification_time = time.time()
            if self.check_signature:
                transaction_before_signed = copy.deepcopy(transaction_to_verify)
                del transaction_before_signed["validator_signature"]
                modulus = transaction_to_verify['validator_rsa_pub_key']["modulus"]
                pub_key = transaction_to_verify['validator_rsa_pub_key']["pub_key"]
                signature = transaction_to_verify["validator_signature"]
                # begin verification
                hash = int.from_bytes(sha256(str(sorted(transaction_before_signed.items())).encode('utf-8')).digest(), byteorder='big')
                hashFromSignature = pow(signature, pub_key, modulus)
                if hash == hashFromSignature:
                    print(f"Signature of transaction from validator {transaction_validator_idx} is verified by {self.role} {self.idx}!")
                    verification_time = (time.time() - verification_time)/self.computation_power
                    return verification_time, True
                else:
                    print(f"Signature invalid. Transaction from validator {transaction_validator_idx} is NOT verified.")
                    return (time.time() - verification_time)/self.computation_power, False
            else:
                print(f"Signature of transaction from validator {transaction_validator_idx} is verified by {self.role} {self.idx}!")
                verification_time = (time.time() - verification_time)/self.computation_power
                return verification_time, True

    def sign_candidate_transaction(self, candidate_transaction):
        signing_time = time.time()
        candidate_transaction['miner_rsa_pub_key'] = self.return_rsa_pub_key()
        if 'miner_signature' in candidate_transaction.keys():
            del candidate_transaction['miner_signature']
        candidate_transaction["miner_signature"] = self.sign_msg(sorted(candidate_transaction.items()))
        signing_time = (time.time() - signing_time)/self.computation_power
        return signing_time

    def mine_block(self, candidate_block, rewards, starting_nonce=0):
        candidate_block.set_mined_by(self.idx)
        pow_mined_block = self.proof_of_work(candidate_block)
        # pow_mined_block.set_mined_by(self.idx)
        pow_mined_block.set_mining_rewards(rewards)
        return pow_mined_block
    
    def proof_of_work(self, candidate_block, starting_nonce=0):
        candidate_block.set_mined_by(self.idx)
        ''' Brute Force the nonce '''
        candidate_block.set_nonce(starting_nonce)
        current_hash = candidate_block.compute_hash()
        # candidate_block.set_pow_difficulty(self.pow_difficulty)
        while not current_hash.startswith('0' * self.pow_difficulty):
            candidate_block.nonce_increment()
            current_hash = candidate_block.compute_hash()
        # return the qualified hash as a PoW proof, to be verified by other devices before adding the block
        # also set its hash as well. block_hash is the same as pow proof
        candidate_block.set_pow_proof(current_hash)
        return candidate_block

    def set_block_generation_time_point(self, block_generation_time_point):
        self.block_generation_time_point = block_generation_time_point
    
    def return_block_generation_time_point(self):
        return self.block_generation_time_point

    def receive_propagated_block(self, received_propagated_block):
        if not received_propagated_block.return_mined_by() in self.black_list:
            self.received_propagated_block = copy.deepcopy(received_propagated_block)
            print(f"Miner {self.idx} has received a propagated block from {received_propagated_block.return_mined_by()}.")
        else:
            print(f"Propagated block miner {received_propagated_block.return_mined_by()} is in miner {self.idx}'s blacklist. Block not accepted.")

    def receive_propagated_validator_block(self, received_propagated_validator_block):
        if not received_propagated_validator_block.return_mined_by() in self.black_list:
            self.received_propagated_validator_block = copy.deepcopy(received_propagated_validator_block)
            print(f"Miner {self.idx} has received a propagated validator block from {received_propagated_validator_block.return_mined_by()}.")
        else:
            print(f"Propagated validator block miner {received_propagated_validator_block.return_mined_by()} is in miner {self.idx}'s blacklist. Block not accepted.")
    
    def return_propagated_block(self):
        return self.received_propagated_block

    def return_propagated_validator_block(self):
        return self.received_propagated_validator_block
        
    def toss_propagated_block(self):
        self.received_propagated_block = None
        
    def toss_ropagated_validator_block(self):
        self.received_propagated_validator_block = None

    def miner_reset_vars_for_new_round(self):
        self.miner_associated_worker_set.clear()
        self.miner_associated_validator_set.clear()
        self.unconfirmmed_transactions.clear()
        self.broadcasted_transactions.clear()
        # self.unconfirmmed_validator_transactions.clear()
        # self.validator_accepted_broadcasted_worker_transactions.clear()
        self.mined_block = None
        self.received_propagated_block = None
        self.received_propagated_validator_block = None
        self.has_added_block = False
        self.the_added_block = None
        self.unordered_arrival_time_accepted_validator_transactions.clear()
        self.miner_accepted_broadcasted_validator_transactions.clear()
        self.block_generation_time_point = None
#		self.block_to_add = None
        self.unordered_propagated_block_processing_queue.clear()
        self.round_end_time = 0
    
    def set_unordered_arrival_time_accepted_validator_transactions(self, unordered_arrival_time_accepted_validator_transactions):
        self.unordered_arrival_time_accepted_validator_transactions = unordered_arrival_time_accepted_validator_transactions
    
    def return_unordered_arrival_time_accepted_validator_transactions(self):
        return self.unordered_arrival_time_accepted_validator_transactions

    def miner_broadcast_validator_transactions(self):
        for peer in self.peer_list:
            if peer.is_online():
                if peer.return_role() == "miner":
                    if not peer.return_idx() in self.black_list:
                        print(f"miner {self.idx} is broadcasting received validator transactions to miner {peer.return_idx()}.")
                        final_broadcasting_unordered_arrival_time_accepted_validator_transactions_for_dest_miner = copy.copy(self.unordered_arrival_time_accepted_validator_transactions)
                        # offline situation similar in validator_broadcast_worker_transactions()
                        for arrival_time, tx in self.unordered_arrival_time_accepted_validator_transactions.items():
                            if not (self.online_switcher() and peer.online_switcher()):
                                del final_broadcasting_unordered_arrival_time_accepted_validator_transactions_for_dest_miner[arrival_time]
                        peer.accept_miner_broadcasted_validator_transactions(self, final_broadcasting_unordered_arrival_time_accepted_validator_transactions_for_dest_miner)
                        print(f"miner {self.idx} has broadcasted {len(final_broadcasting_unordered_arrival_time_accepted_validator_transactions_for_dest_miner)} validator transactions to miner {peer.return_idx()}.")
                    else:
                        print(f"Destination miner {peer.return_idx()} is in miner {self.idx}'s black_list. broadcasting skipped for this dest miner.")

    def accept_miner_broadcasted_validator_transactions(self, source_device, unordered_transaction_arrival_queue_from_source_miner):
        # discard malicious node
        if not source_device.return_idx() in self.black_list:
            self.miner_accepted_broadcasted_validator_transactions.append({'source_device_link_speed': source_device.return_link_speed(),'broadcasted_transactions': copy.deepcopy(unordered_transaction_arrival_queue_from_source_miner)})
            print(f"{self.role} {self.idx} has accepted validator transactions from {source_device.return_role()} {source_device.return_idx()}")
        else:
            print(f"Source miner {source_device.return_role()} {source_device.return_idx()} is in {self.role} {self.idx}'s black list. Broadcasted transactions not accepted.")
    
    def return_accepted_broadcasted_validator_transactions(self):
        return self.miner_accepted_broadcasted_validator_transactions

    def set_candidate_transactions_for_final_mining_queue(self, final_transactions_arrival_queue):
        self.final_candidate_transactions_queue_to_mine = final_transactions_arrival_queue

    def return_final_candidate_transactions_mining_queue(self):
        return self.final_candidate_transactions_queue_to_mine

    ''' validator '''
    def validator_reset_vars_for_new_round(self):
        self.validation_rewards_this_round = 0
        # self.accuracies_this_round = {}
        self.has_added_block = False
        self.the_added_block = None
        self.validator_associated_miner = None
        self.validator_local_accuracy = None
        self.validator_associated_worker_set.clear()
        #self.post_validation_transactions.clear()
        #self.broadcasted_post_validation_transactions.clear()
        self.unordered_arrival_time_accepted_worker_transactions.clear()
        self.final_transactions_queue_to_validate.clear()
        self.validator_accepted_broadcasted_worker_transactions.clear()
        self.post_validation_transactions_queue.clear()
        self.round_end_time = 0

    def add_post_validation_transaction_to_queue(self, transaction_to_add):
        self.post_validation_transactions_queue.append(transaction_to_add)
    
    def return_post_validation_transactions_queue(self):
        return self.post_validation_transactions_queue

    def return_online_workers(self):
        online_workers_in_peer_list = set()
        for peer in self.peer_list:
            if peer.is_online():
                if peer.return_role() == "worker":
                    online_workers_in_peer_list.add(peer)
        return online_workers_in_peer_list


    def return_validations_and_signature(self, comm_round):
        validation_transaction_dict = {'validator_device_idx': self.idx, 'round_number': comm_round, 'accuracies_this_round': copy.deepcopy(self.accuracies_this_round), 'validation_effort_rewards': self.validation_rewards_this_round, "rsa_pub_key": self.return_rsa_pub_key()}
        validation_transaction_dict["signature"] = self.sign_msg(sorted(validation_transaction_dict.items()))
        return validation_transaction_dict

    def add_worker_to_association(self, worker_device):
        if not worker_device.return_idx() in self.black_list:
            self.associated_worker_set.add(worker_device)
        else:
            print(f"WARNING: {worker_device.return_idx()} in validator {self.idx}'s black list. Not added by the validator.")

    def associate_with_miner(self):
        miners_in_peer_list = set()
        for peer in self.peer_list:
            if peer.return_role() == "miner":
                if not peer.return_idx() in self.black_list:
                    miners_in_peer_list.add(peer)
        if not miners_in_peer_list:
            return False
        self.validator_associated_miner = random.sample(miners_in_peer_list, 1)[0]
        return self.validator_associated_miner


    ''' miner and validator '''
    def add_device_to_association(self, to_add_device):
        if not to_add_device.return_idx() in self.black_list:
            vars(self)[f'{self.role}_associated_{to_add_device.return_role()}_set'].add(to_add_device)
        else:
            print(f"WARNING: {to_add_device.return_idx()} in {self.role} {self.idx}'s black list. Not added by the {self.role}.")

    def return_associated_workers(self):
        return vars(self)[f'{self.role}_associated_worker_set']

    def sign_block(self, block_to_sign):
        block_to_sign.set_signature(self.sign_msg(block_to_sign.__dict__))

    def add_unconfirmmed_transaction(self, unconfirmmed_transaction, souce_device_idx):
        if not souce_device_idx in self.black_list:
            self.unconfirmmed_transactions.append(copy.deepcopy(unconfirmmed_transaction))
            print(f"{souce_device_idx}'s transaction has been recorded by {self.role} {self.idx}")
        else:
            print(f"Source device {souce_device_idx} is in the black list of {self.role} {self.idx}. Transaction has not been recorded.")

    def return_unconfirmmed_transactions(self):
        return self.unconfirmmed_transactions

    def broadcast_transactions(self):
        for peer in self.peer_list:
            if peer.is_online():
                if peer.return_role() == self.role:
                    if not peer.return_idx() in self.black_list:
                        print(f"{self.role} {self.idx} is broadcasting transactions to {peer.return_role()} {peer.return_idx()}.")
                        peer.accept_broadcasted_transactions(self, self.unconfirmmed_transactions)
                    else:
                        print(f"Destination {peer.return_role()} {peer.return_idx()} is in {self.role} {self.idx}'s black_list. broadcasting skipped.")

    def accept_broadcasted_transactions(self, source_device, broadcasted_transactions):
        # discard malicious node
        if not source_device.return_idx() in self.black_list:
            self.broadcasted_transactions.append(copy.deepcopy(broadcasted_transactions))
            print(f"{self.role} {self.idx} has accepted transactions from {source_device.return_role()} {source_device.return_idx()}")
        else:
            print(f"Source {source_device.return_role()} {source_device.return_idx()} is in {self.role} {self.idx}'s black list. Transaction not accepted.")

    ''' worker and validator '''

    def set_mined_block(self, mined_block):
        self.mined_block = mined_block

    def return_mined_block(self):
        return self.mined_block

    def associate_with_device(self, to_associate_device_role):
        to_associate_device = vars(self)[f'{self.role}_associated_{to_associate_device_role}']
        shuffled_peer_list = list(self.peer_list)
        random.shuffle(shuffled_peer_list)
        for peer in shuffled_peer_list:
            # select the first found eligible device from a shuffled order
            if peer.return_role() == to_associate_device_role and peer.is_online():
                if not peer.return_idx() in self.black_list:
                    to_associate_device = peer
        if not to_associate_device:
            # there is no device matching the required associated role in this device's peer list
            return False
        print(f"{self.role} {self.idx} associated with {to_associate_device.return_role()} {to_associate_device.return_idx()}")
        return to_associate_device

    ''' validator '''

    def set_unordered_arrival_time_accepted_worker_transactions(self, unordered_transaction_arrival_queue):
        self.unordered_arrival_time_accepted_worker_transactions = unordered_transaction_arrival_queue

    def return_unordered_arrival_time_accepted_worker_transactions(self):
        return self.unordered_arrival_time_accepted_worker_transactions

    def validator_broadcast_worker_transactions(self):
        for peer in self.peer_list:
            if peer.is_online():
                if peer.return_role() == "validator":
                    if not peer.return_idx() in self.black_list:
                        print(f"validator {self.idx} is broadcasting received validator transactions to validator {peer.return_idx()}.")
                        final_broadcasting_unordered_arrival_time_accepted_worker_transactions_for_dest_validator = copy.copy(self.unordered_arrival_time_accepted_worker_transactions)
                        # if offline, it's like the broadcasted transaction was not received, so skip a transaction
                        for arrival_time, tx in self.unordered_arrival_time_accepted_worker_transactions.items():
                            if not (self.online_switcher() and peer.online_switcher()):
                                del final_broadcasting_unordered_arrival_time_accepted_worker_transactions_for_dest_validator[arrival_time]
                        # in the real distributed system, it should be broadcasting transaction one by one. Here we send the all received transactions(while online) and later calculate the order for the individual broadcasting transaction's arrival time mixed with the transactions itself received
                        peer.accept_validator_broadcasted_worker_transactions(self, final_broadcasting_unordered_arrival_time_accepted_worker_transactions_for_dest_validator)
                        print(f"validator {self.idx} has broadcasted {len(final_broadcasting_unordered_arrival_time_accepted_worker_transactions_for_dest_validator)} worker transactions to validator {peer.return_idx()}.")
                    else:
                        print(f"Destination validator {peer.return_idx()} is in this validator {self.idx}'s black_list. broadcasting skipped for this dest validator.")

    def accept_validator_broadcasted_worker_transactions(self, source_validator, unordered_transaction_arrival_queue_from_source_validator):
        if not source_validator.return_idx() in self.black_list:
            self.validator_accepted_broadcasted_worker_transactions.append({'source_validator_link_speed': source_validator.return_link_speed(),'broadcasted_transactions': copy.deepcopy(unordered_transaction_arrival_queue_from_source_validator)})
            print(f"validator {self.idx} has accepted worker transactions from validator {source_validator.return_idx()}")
        else:
            print(f"Source validator {source_validator.return_idx()} is in validator {self.idx}'s black list. Broadcasted transactions not accepted.")

    def return_accepted_broadcasted_worker_transactions(self):
        return self.validator_accepted_broadcasted_worker_transactions

    def set_transaction_for_final_validating_queue(self, final_transactions_arrival_queue):
        self.final_transactions_queue_to_validate = final_transactions_arrival_queue

    def return_final_transactions_validating_queue(self):
        return self.final_transactions_queue_to_validate

    # def validator_update_model_by_one_epoch_and_validate_local_accuracy(self, opti):
    #     #*********************************************************************************************需要改**********************************************************************************************************
    #     # return time spent
    #     print(f"validator {self.idx} is performing one epoch of local update and validation")
    #     if self.computation_power == 0:
    #         print(f"validator {self.idx} has computation power 0 and will not be able to complete this validation")
    #         return float('inf')
    #     else:
    #         updated_net = copy.deepcopy(self.net)
    #         currently_used_lr = 0.01
    #         for param_group in self.opti.param_groups:
    #             currently_used_lr = param_group['lr']
    #         # by default use SGD. Did not implement others
    #         if opti == 'SGD':
    #             validation_opti = optim.SGD(updated_net.parameters(), lr=currently_used_lr)
    #         local_validation_time = time.time()
    #         for data, label in self.train_dl:
    #             data, label = data.to(self.dev), label.to(self.dev)
    #             preds = updated_net(data)
    #             loss = self.loss_func(preds, label)
    #             loss.backward()
    #             validation_opti.step()
    #             validation_opti.zero_grad()
    #         # validate by local test set
    #         with torch.no_grad():
    #             sum_accu = 0
    #             num = 0
    #             for data, label in self.test_dl:
    #                 data, label = data.to(self.dev), label.to(self.dev)
    #                 preds = updated_net(data)
    #                 preds = torch.argmax(preds, dim=1)
    #                 sum_accu += (preds == label).float().mean()
    #                 num += 1
    #         self.validator_local_accuracy = sum_accu / num
    #         print(f"validator {self.idx} locally updated model has accuracy {self.validator_local_accuracy} on its local test set")
    #         return (time.time() - local_validation_time)/self.computation_power
    def validator_update_model_by_one_epoch_and_validate_local_accuracy(self, config, opti, model):
        # *********************************************************************************************需要改**********************************************************************************************************
        def evals(model, data_loader, metric, config, clean_data, mode='Test'):  # 验证和测试方法
            # setup_seed(3407)

            y_pred, y_true, time_lst = [], [], []
            metrics_future = Metric(T_p=config.model.T_p)
            metrics_history = Metric(T_p=config.model.T_h)
            model.eval()

            samples, targets = [], []
            for i, batch in enumerate(data_loader):
                # 在验证集上,每个batch是个list,带有4个tensor,future,history,pow_w,pow_d
                # (64,6,7,1),(64,12,7,1),(64,12),(64,12)
                if i > 0 and config.is_test: break  # 如果is_test=True直接break
                time_start = timer()

                future, history, pos_w, pos_d = to_device(batch,
                                                          config.device)  # target:(B,T,V,1), history:(B,T,V,1), pos_w: (B,1), pos_d:(B,T,1)
                # (64,6,7,1),(64,12,7,1),(64,12),(64,12)

                x = torch.cat((history, future), dim=1).to(config.device)  # in cpu (B, T, V, F), T =  T_h + T_p

                x_masked = torch.cat((history, torch.zeros_like(future)), dim=1).to(config.device)  # (B, T, V, F)
                targets.append(x.cpu())
                x = x.transpose(1, 3)  # (B, F, V, T),  #(64,1,7,18)
                x_masked = x_masked.transpose(1, 3)  # (B, F, V, T)  #(64,1,7,18)

                # n_samples = 1 if mode == 'Val' else config.n_samples # mode == 'Val'时 n_samples = 1, 该方法默认mode=Test,也可用下行代码,在main方法中mode=Val
                n_samples = config.n_samples

                # 下方x_hat即为mask之后的生成样本,每个batch都生成n_samples个样本
                x_hat = model((x_masked, pos_w, pos_d), n_samples)  # (B, n_samples, F, V, T),(64,100,1,7,18)

                samples.append(x_hat.transpose(2, 4).cpu())  # samples是个List, 第一个样本(64,100,18,7,1)

                if x_hat.shape[-1] != (config.model.T_h + config.model.T_p): x_hat = x_hat.transpose(2, 4)
                # assert x.shape == x_hat.shape, f"shape of x ({x.shape}) does not equal to shape of x_hat ({x_hat.shape})"

                time_lst.append((timer() - time_start))
                x, x_hat = clean_data.reverse_normalization(x), clean_data.reverse_normalization(
                    x_hat)  # x:(64,1,7,24) , x_hat:(64,100,1,7,24),注意到最后一个batch时候，可能不是batch_size的整数
                x_hat = x_hat.detach()
                f_x, f_x_hat = x[:, :, :, -config.model.T_p:], x_hat[:, :, :, :, -config.model.T_p:]  # future
                # f_x :(64,1,7,12), f_x_hat:(64,100,1,7,12),最后一个维度，从倒数第T_p个开始取，结果即为预测结果

                _y_true_ = f_x.transpose(1, 3).cpu().numpy()  # y_true: (B, T_p, V, D),类型ndarray,(64,12,7,1)
                _y_pred_ = f_x_hat.transpose(2,
                                             4).cpu().numpy()  # y_pred: (B, n_samples, T_p, V, D), (64,100,12,7,1)
                # ***********************注意上行代码：每个batch都生成一个tensor，每个tensor带有的真实样本由n_samples决定
                _y_pred_ = np.clip(_y_pred_, 0, np.inf)  # 截断
                metrics_future.update_metrics(_y_true_, _y_pred_)  # metrics_future是个metric类，更新指标信息

                y_pred.append(
                    _y_pred_)  # 是一个list,每一个batch生成一个tensor,(64,100,12,7,1),注意最后一个到batch的时候，可能无法被batch_size整除，出现(28,1,12,170,1)
                y_true.append(_y_true_)  # (64,12,7,1)

                h_x, h_x_hat = x[:, :, :, :config.model.T_h], x_hat[:, :, :, :,
                                                              :config.model.T_h]  # 历史结果，最后一个维度从0取到T_h
                _y_true_ = h_x.transpose(1, 3).cpu().numpy()  # y_true: (B, T_p, V, D)
                _y_pred_ = h_x_hat.transpose(2, 4).cpu().numpy()
                _y_pred_ = np.clip(_y_pred_, 0, np.inf)
                metrics_history.update_metrics(_y_true_, _y_pred_)

            # ***********************此处结束循环************************************************
            y_true = np.concatenate(y_true,
                                    axis=0)  # ndarray,(3548,12,170,1),再次提醒，第一个维度是batch,每个batch有64个样本，对于每一个样本都有n_samples个新样本生成,注意最后一个batch整除问题
            y_pred = np.concatenate(y_pred, axis=0)  # ndarray,(3548,1,12,170,1)

            time_cost = np.sum(time_lst)  # 总时间
            # metric.update_metrics(y_true, y_pred) #计算全部样本的评价指标
            # metric.update_best_metrics(epoch=epoch) #记录最优指标的epoch
            metric.metrics['time'] = time_cost
            # np.save(r"C:\Users\75102\Desktop\第三篇\实验数据\dataset2_y_true_eval_100epoch_node5_node9.npy", y_true)
            # np.save(r"C:\Users\75102\Desktop\第三篇\实验数据\dataset2_y_pred_eval_100epoch_node4_node9.npy", y_pred)

            return model,metrics_future.metrics['crps'],time_cost
        # return time spent
        print(f"validator {self.idx} is performing one epoch of local update and validation")

        updated_net = copy.deepcopy(self.net)
        currently_used_lr = 0.01
        for param_group in self.opti.param_groups:
            currently_used_lr = param_group['lr']
        # by default use SGD. Did not implement others
        if opti == 'SGD':
            validation_opti = optim.SGD(updated_net.parameters(), lr=currently_used_lr)
        local_validation_time = time.time()

        metrics_val = Metric(T_p=config.model.T_h + config.model.T_p)

        model,vali_crps,local_validation_time = evals(model, self.test_dl, metrics_val, config, self.clean_data, mode='Val')

        print(f"validator {self.idx} locally updated model has CRPS {vali_crps} on its local test set")

        return vali_crps,local_validation_time






            # return (time.time() - local_validation_time) / self.computation_power

    # TODO validator_threshold
    #********************************************************************************************下面的validate_worker_transaction方法需要改
    def validate_worker_transaction(self, transaction_to_validate, rewards, log_files_folder_path, comm_round, malicious_validator_on,local_validation_time,vali_crps,worker_crps):
        #transaction_to_validate 是个dict，记录了worker index, rewards, local parameters, signature, public key等
        self.local_validation_time = local_validation_time
        self.validator_local_accuracy = vali_crps


        log_files_folder_path_comm_round = f"{log_files_folder_path}/comm_{comm_round}"
        if self.computation_power == 0:
            print(f"validator {self.idx} has computation power 0 and will not be able to validate this transaction in time")
            return False, False
        else:
            worker_transaction_device_idx = transaction_to_validate['worker_device_idx']  #worker_transaction_device_idx='device_1'
            if worker_transaction_device_idx in self.black_list:
                print(f"{worker_transaction_device_idx} is in validator's blacklist. Trasaction won't get validated.")
                return False, False
            validation_time = time.time()

            if self.check_signature:
                transaction_before_signed = copy.deepcopy(transaction_to_validate)
                del transaction_before_signed["worker_signature"]
                modulus = transaction_to_validate['worker_rsa_pub_key']["modulus"]
                pub_key = transaction_to_validate['worker_rsa_pub_key']["pub_key"]
                signature = transaction_to_validate["worker_signature"]

                # begin validation
                # 1 - verify signature, ok
                hash = int.from_bytes(sha256(str(sorted(transaction_before_signed.items())).encode('utf-8')).digest(), byteorder='big')
                hashFromSignature = pow(signature, pub_key, modulus)
                if hash == hashFromSignature:
                    print(f"Signature of transaction from worker {worker_transaction_device_idx} is verified by validator {self.idx}!")
                    transaction_to_validate['worker_signature_valid'] = True
                else:
                    print(f"Signature invalid. Transaction from worker {worker_transaction_device_idx} does NOT pass verification.")
                    # will also add sig not verified transaction due to the validator's verification effort and its rewards needs to be recorded in the block
                    transaction_to_validate['worker_signature_valid'] = False
            else:
                print(f"Signature of transaction from worker {worker_transaction_device_idx} is verified by validator {self.idx}!")
                transaction_to_validate['worker_signature_valid'] = True

            # 2 - validate worker's local_updates_params if worker's signature is valid
            if transaction_to_validate['worker_signature_valid']:

                # accuracy validated by worker's update
                accuracy_by_worker_update_using_own_data = worker_crps      #需要改





                #accuracy_by_worker_update_using_own_data= tensor(0.325)，是方法validate_model_weights的返回值

                # if worker's accuracy larger, or lower but the difference falls within the validator threshold value
                # , meaning worker's updated model favors validator's dataset
                # , so their updates are in the same direction - True
                # , otherwise False. We do not consider the accuracy gap so far, meaning if worker's update is way too good, it is still fine
                print(f'validator updated model accuracy - {self.validator_local_accuracy}')
                #***********self.validator_local_accuracy是方法validator_update_model_by_one_epoch_and_validate_local_accuracy的返回值*************************************************************************************

                print(f"After applying worker's update, model accuracy becomes - {accuracy_by_worker_update_using_own_data}")



                # record their accuracies and difference for choosing a good validator threshold
                #  ***************************************************************************************************最后再需要改的 ******************************************************************************************************
                is_malicious_validator = "M" if self.is_malicious else "B"
                with open(f"{log_files_folder_path_comm_round}/validator_{self.idx}_{is_malicious_validator}_validation_records_comm_{comm_round}.txt", "a") as file:
                    is_malicious_node = "M" if self.devices_dict[worker_transaction_device_idx].return_is_malicious() else "B"

                    file.write(f"{accuracy_by_worker_update_using_own_data - self.validator_local_accuracy}: validator {self.return_idx()} {is_malicious_validator} in round {comm_round} evluating worker {worker_transaction_device_idx}, diff = v_acc:{self.validator_local_accuracy} - w_acc:{accuracy_by_worker_update_using_own_data} {worker_transaction_device_idx}_maliciousness: {is_malicious_node}\n")

                if accuracy_by_worker_update_using_own_data - self.validator_local_accuracy < self.validator_threshold * -1: #validator_threshold=1
                    #如果差值大于阈值，认定为suspiciously malicious
                    transaction_to_validate['update_direction'] = False
                    print(f"NOTE: worker {worker_transaction_device_idx}'s updates is deemed as suspiciously malicious by validator {self.idx}")

                    # is it right?
                    if not self.devices_dict[worker_transaction_device_idx].return_is_malicious():
                        print(f"Warning - {worker_transaction_device_idx} is benign and this validation is wrong.")
                        # for experiments
                        with open(f"{log_files_folder_path}/false_negative_good_nodes_inside_victims.txt", 'a') as file:
                            file.write(f"{self.validator_local_accuracy - accuracy_by_worker_update_using_own_data} = current_validator_accuracy {self.validator_local_accuracy} - accuracy_by_worker_update_using_own_data {accuracy_by_worker_update_using_own_data} , by validator {self.idx} on worker {worker_transaction_device_idx} in round {comm_round}\n")
                    else:
                        with open(f"{log_files_folder_path}/true_negative_malicious_nodes_inside_caught.txt", 'a') as file:
                            file.write(f"{self.validator_local_accuracy - accuracy_by_worker_update_using_own_data} = current_validator_accuracy {self.validator_local_accuracy} - accuracy_by_worker_update_using_own_data {accuracy_by_worker_update_using_own_data} , by validator {self.idx} on worker {worker_transaction_device_idx} in round {comm_round}\n")
                else:
                    transaction_to_validate['update_direction'] = True
                    # #如果差值小于阈值，认定为good
                    print(f"worker {worker_transaction_device_idx}'s' updates is deemed as GOOD by validator {self.idx}")
                    # is it right?
                    if self.devices_dict[worker_transaction_device_idx].return_is_malicious():
                        print(f"Warning - {worker_transaction_device_idx} is malicious and this validation is wrong.")
                        # for experiments
                        with open(f"{log_files_folder_path}/false_positive_malious_nodes_inside_slipped.txt", 'a') as file:
                            file.write(f"{self.validator_local_accuracy - accuracy_by_worker_update_using_own_data} = current_validator_accuracy {self.validator_local_accuracy} - accuracy_by_worker_update_using_own_data {accuracy_by_worker_update_using_own_data} , by validator {self.idx} on worker {worker_transaction_device_idx} in round {comm_round}\n")
                    else:
                        with open(f"{log_files_folder_path}/true_positive_good_nodes_inside_correct.txt", 'a') as file:
                            file.write(f"{self.validator_local_accuracy - accuracy_by_worker_update_using_own_data} = current_validator_accuracy {self.validator_local_accuracy} - accuracy_by_worker_update_using_own_data {accuracy_by_worker_update_using_own_data} , by validator {self.idx} on worker {worker_transaction_device_idx} in round {comm_round}\n")
                if self.is_malicious and malicious_validator_on:
                    old_voting = transaction_to_validate['update_direction']
                    transaction_to_validate['update_direction'] = not transaction_to_validate['update_direction']
                    with open(f"{log_files_folder_path_comm_round}/malicious_validator_log.txt", 'a') as file:
                        file.write(f"malicious validator {self.idx} has flipped the voting of worker {worker_transaction_device_idx} from {old_voting} to {transaction_to_validate['update_direction']} in round {comm_round}\n")
                transaction_to_validate['validation_rewards'] = rewards
            else:
                transaction_to_validate['update_direction'] = 'N/A'
                transaction_to_validate['validation_rewards'] = 0
            transaction_to_validate['validation_done_by'] = self.idx
            validation_time = (time.time() - validation_time)/self.computation_power
            transaction_to_validate['validation_time'] = validation_time
            transaction_to_validate['validator_rsa_pub_key'] = self.return_rsa_pub_key()
            # assume signing done in negligible time
            transaction_to_validate["validator_signature"] = self.sign_msg(sorted(transaction_to_validate.items()))
            return validation_time, transaction_to_validate

class DevicesInNetwork(object):
    def __init__(self, config, is_iid, batch_size, learning_rate, loss_func, opti, num_devices, network_stability, net, dev, knock_out_rounds, lazy_worker_knock_out_rounds, shard_test_data, miner_acception_wait_time, miner_accepted_transactions_size_limit, validator_threshold, pow_difficulty, even_link_speed_strength, base_data_transmission_speed, even_computation_power, malicious_updates_discount, num_malicious, noise_variance, check_signature, not_resync_chain):
        self.config = config
        self.is_iid = is_iid
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.loss_func = loss_func
        self.opti = opti
        self.num_devices = num_devices
        self.net = net
        self.dev = dev
        self.devices_set = {}  #
        self.knock_out_rounds = knock_out_rounds
        self.lazy_worker_knock_out_rounds = lazy_worker_knock_out_rounds

        # self.test_data_loader = None
        self.default_network_stability = network_stability
        self.shard_test_data = shard_test_data  #0
        self.even_link_speed_strength = even_link_speed_strength
        self.base_data_transmission_speed = base_data_transmission_speed
        self.even_computation_power = even_computation_power
        self.num_malicious = num_malicious
        self.malicious_updates_discount = malicious_updates_discount
        self.noise_variance = noise_variance
        self.check_signature = check_signature
        self.not_resync_chain = not_resync_chain

        # distribute dataset
        ''' validator '''
        self.validator_threshold = validator_threshold

        ''' miner '''
        self.miner_acception_wait_time = miner_acception_wait_time
        self.miner_accepted_transactions_size_limit = miner_accepted_transactions_size_limit
        self.pow_difficulty = pow_difficulty

        ''' shard '''
        self.data_set_balanced_allocation(self.config)   #调用下面方法了

    # distribute the dataset evenly to the devices
    def data_set_balanced_allocation(self,config):

        # # read dataset
        # mnist_dataset = DatasetLoad(self.data_set_name, self.is_iid) #
        #
        # # perpare training data
        # train_data = mnist_dataset.train_data  #train_data:(60000,784)
        # train_label = mnist_dataset.train_label #train_label:(60000,10)
        #
        # # shard dataset and distribute among devices
        # # shard train
        # shard_size_train = mnist_dataset.train_data_size // self.num_devices // 2  #6000
        # shards_id_train = np.random.permutation(mnist_dataset.train_data_size // shard_size_train)  #[8 5 2 9 6 1 7 0 3 4],类似切片份数的起始索引，具有随机性
        #
        # # perpare test data
        # if not self.shard_test_data:  #0
        #     test_data = torch.tensor(mnist_dataset.test_data) #tensor(10000,787)
        #     test_label = torch.argmax(torch.tensor(mnist_dataset.test_label), dim=1)  #(10000,)
        #
        #     #把test_data和test_label用dataloader打包,注意train_data和train_label是分开的，类型都为ndarray
        #     test_data_loader = DataLoader(TensorDataset(test_data, test_label), batch_size=100, shuffle=False)
        # else:  #skip
        #     test_data = mnist_dataset.test_data
        #     test_label = mnist_dataset.test_label
        #
        #     # shard test
        #     shard_size_test = mnist_dataset.test_data_size // self.num_devices // 2
        #     shards_id_test = np.random.permutation(mnist_dataset.test_data_size // shard_size_test)

        # Load training dataset
        clean_data = CleanDataset(config)  # clean_data为含有label和feature的类


        
        malicious_nodes_set = []
        if self.num_malicious: #如果未指定恶意节点，则随机选取num_malicious个恶意的device,如果num_malicious为0，则malicious_nodes_set=[]
            malicious_nodes_set = random.sample(range(self.num_devices), self.num_malicious)

        #读取全部的数据后，对整体的train和test分配到每个device, train_data:(60000,784), train_label:(60000,10), test_data (10000,784) , test_label (10000)
        for i in range(self.num_devices): #遍历每一个Device,分配train和test
            is_malicious = False

            # # make it more random by introducing two shards
            # shards_id_train1 = shards_id_train[i * 2]  #8,4
            # shards_id_train2 = shards_id_train[i * 2 + 1]  #5,2
            #
            # # distribute training data
            # data_shards1 = train_data[shards_id_train1 * shard_size_train: shards_id_train1 * shard_size_train + shard_size_train] #ndarray(6000,784)
            # data_shards2 = train_data[shards_id_train2 * shard_size_train: shards_id_train2 * shard_size_train + shard_size_train]
            #
            # label_shards1 = train_label[shards_id_train1 * shard_size_train: shards_id_train1 * shard_size_train + shard_size_train] #(6000,10)
            # label_shards2 = train_label[shards_id_train2 * shard_size_train: shards_id_train2 * shard_size_train + shard_size_train]
            #
            # local_train_data, local_train_label = np.vstack((data_shards1, data_shards2)), np.vstack((label_shards1, label_shards2)) #(12000,10) ,(12000)
            # local_train_label = np.argmax(local_train_label, axis=1)  #(12000,)
            #
            # # distribute test data
            # if self.shard_test_data: #skip
            #     shards_id_test1 = shards_id_test[i * 2]
            #     shards_id_test2 = shards_id_test[i * 2 + 1]
            #
            #     data_shards1 = test_data[shards_id_test1 * shard_size_test: shards_id_test1 * shard_size_test + shard_size_test]
            #     data_shards2 = test_data[shards_id_test2 * shard_size_test: shards_id_test2 * shard_size_test + shard_size_test]
            #     label_shards1 = test_label[shards_id_test1 * shard_size_test: shards_id_test1 * shard_size_test + shard_size_test]
            #     label_shards2 = test_label[shards_id_test2 * shard_size_test: shards_id_test2 * shard_size_test + shard_size_test]
            #     local_test_data, local_test_label = np.vstack((data_shards1, data_shards2)), np.vstack((label_shards1, label_shards2))
            #     local_test_label = torch.argmax(torch.tensor(local_test_label), dim=1)
            #     test_data_loader = DataLoader(TensorDataset(torch.tensor(local_test_data), torch.tensor(local_test_label)), batch_size=100, shuffle=False)

            train_dataset = WindDataset(clean_data,
                                        (0 + config.model.T_p, config.data.val_start_idx - config.model.T_p + 1),
                                        config)  # 训练集切片, 起始索引6,val_start_idx:12393
            train_loader = torch.utils.data.DataLoader(train_dataset, config.batch_size, shuffle=True, pin_memory=True)

            val_dataset = WindDataset(clean_data, (
                config.data.val_start_idx + config.model.T_p, config.data.test_start_idx - config.model.T_p + 1),
                                      config)
            # val_dataset   = TrafficDataset(clean_data, (config.data.val_start_idx + config.model.T_p, config.data.val_start_idx + config.model.T_p + 512), config)
            val_loader = torch.utils.data.DataLoader(val_dataset, 64, shuffle=False)  # 64代表验证集上的batch_size

            test_dataset = WindDataset(clean_data, (config.data.test_start_idx + config.model.T_p, -1),
                                       config)  # (18603,-1)
            test_loader = torch.utils.data.DataLoader(test_dataset, 64, shuffle=False)


            # assign data to a device and put in the devices set
            if i in malicious_nodes_set:
                is_malicious = True
                # add Gussian Noise

            device_idx = f'device_{i+1}'  #分配给每一个device


            #在一个devive拿到自己的数据后，得到Device类，确定了数据，是否为恶意节点等设置。
            #其中，只有数据是和其它节点不同的，其它参数设置，在建立DeviceInNetwork时已经传入
            a_device = Device(device_idx
                              , train_loader  #train_data
                              # , torch.tensor(local_train_label))   #train_label
                              , val_loader  #test_loader
                              , config
                              , clean_data
                              , self.batch_size
                              , self.learning_rate
                              , self.loss_func
                              , self.opti
                              , self.default_network_stability
                              , self.net
                              , self.dev
                              , self.miner_acception_wait_time
                              , self.miner_accepted_transactions_size_limit
                              , self.validator_threshold
                              , self.pow_difficulty
                              , self.even_link_speed_strength
                              , self.base_data_transmission_speed
                              , self.even_computation_power
                              , is_malicious
                              , self.noise_variance
                              , self.check_signature
                              , self.not_resync_chain
                              , self.malicious_updates_discount
                              , self.knock_out_rounds
                              , self.lazy_worker_knock_out_rounds)
            # device index starts from 1
            #下面的devices_set是一个字典，记录了每个device
            self.devices_set[device_idx] = a_device
            print(f"Sharding dataset to {device_idx} done.")
        print(f"Sharding dataset done!")