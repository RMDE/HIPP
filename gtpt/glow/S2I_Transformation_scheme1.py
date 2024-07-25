import numpy as np
import time


def comb(sub_n, up_m): # 排列组合C(n,m)
    if sub_n < up_m or up_m == 0:
        return 0
    return np.math.factorial(sub_n)//np.math.factorial(up_m)//np.math.factorial(sub_n-up_m)


def bool2int(x): # bool低位在前
    y = 0
    for i, j in enumerate(x): # enumerate：得到序列中每个元素（下标，元素值）
        if j == '1':
            y += 1 << i
    return y


def int2bool(x, length=-1):
    if length == 0:
        return ''
    y = bin(x)[2:] # 去掉开头的‘0b’
    y = y[::-1] # 改为低位在前
    if length > len(y):
        y = y + '0' * (length - len(y))
    return y



def random_sequence(n, key): # 根据密钥生成随机位置序列[0~n-1]
    sequence = np.array(range(n))
    np.random.seed(key)
    current_index = n - 1
    while current_index: # 随机生成互换元素位置的下标
        to_index = np.math.floor(np.random.rand()*current_index)
        temp = sequence[current_index]
        sequence[current_index] = sequence[to_index]
        sequence[to_index] = temp
        current_index = current_index - 1
    return sequence



def array_random_shuffle(array, key): # 序列置乱，根据随机生成的位置序列对array进行置乱
    if isinstance(array, list):
        array = np.array(array)
    sequence = random_sequence(len(array), key)
    return array[sequence]



def array_recover(array, key): # 序列恢复
    if isinstance(array, list):
        array = np.array(array)
    sequence = random_sequence(len(array), key)
    sequence = np.argsort(sequence) # argsort：将序列按照从小到大排序，并返回排序后的下标
    return array[sequence]
 

def grouping(elem, interval): # 输入：待划分的元素，各区间右取值
    if len(elem.shape) != 1:
        elem = elem.reshape(-1) # 将元素改为一维
    group_list = np.zeros(len(elem), np.int16) # 存储每个元素对应的区间编号
    group_num_list = np.zeros(len(interval) + 1, np.int16) # 记录区间元素个数
    pre_interval = -np.Inf
    for i, each_interval in enumerate(interval):
        cur_group_pos = np.logical_and(elem > pre_interval, elem <= each_interval) # 判断哪一些元素在该区间内
        group_list[cur_group_pos] = i # 对于处于该区间的元素，赋予其区间编号
        group_num_list[i] = len(group_list[cur_group_pos]) # 记录划分给改区间的元素个数
        pre_interval = each_interval # 下一个区间的左取值为上一个区间的右取值
    fin_group_pos = elem > pre_interval # 标出位于所有区间右侧的元素
    group_list[fin_group_pos] = len(interval) # 将不在所有区间划分内的元素归为右侧一个大区间
    group_num_list[len(interval)] = len(group_list[fin_group_pos]) # 记录在最右侧大区间内的元素个数
    return group_list, group_num_list


def message_split(message, group_num_list, show_capacity=False): # 输入：私密信息，各区间元素个数
    # message_seq = np.zeros(len(group_num_list), np.int32)
    message_seq = [0] * len(group_num_list)
    remain_elems_num = np.sum(group_num_list) # 剩余元素个数
    capacity = 0
    message_p = 0 # 记录当前M遍历位置
    for i, group in enumerate(group_num_list): # 对于每一个区间内元素个数对M进行划段
        situations = comb(remain_elems_num, group) # 计算在剩余位置放入该区间所有元素的排列数量
        if situations < 2: # 单纯只有一种情况
            continue
        bits = 0
        while situations // 2 > 0: # 计算该区间内的像素排列与M的几位bits对应
            situations = situations // 2
            bits += 1
        if show_capacity:
            capacity += bits
        if message_p < len(message): # 没有遍历完M
            message_seq[i] = bool2int(message[message_p:message_p+bits])
            message_p += bits
        elif message_p < len(message) + bits:
            message_seq[i] = bool2int(message[message_p:])
            message_p += bits
        else:
            message_seq[i] = 0
        remain_elems_num -= group
    if show_capacity:
        print('capacity:', capacity, 'bits')
    return message_seq # 返回分段后的M，每一段对应一个区间Gi


def message_split_with_capacity(message, group_num_list): # 比上面的函数多返回一个capacity
    # message_seq = np.zeros(len(group_num_list), np.int32)
    message_seq = [0] * len(group_num_list)
    remain_elems_num = np.sum(group_num_list)
    capacity = 0
    message_p = 0
    for i, group in enumerate(group_num_list):
        situations = comb(remain_elems_num, group)
        if situations < 2:
            continue
        bits = 0
        while situations // 2 > 0:
            situations = situations // 2
            bits += 1
        capacity += bits
        if message_p < len(message):
            message_seq[i] = bool2int(message[message_p:message_p+bits])
            message_p += bits
        elif message_p < len(message) + bits:
            message_seq[i] = bool2int(message[message_p:])
            message_p += bits
        else:
            message_seq[i] = 0
        remain_elems_num -= group
    return message_seq, capacity


def pos_op(interval, total_pos): # pos位置选择
    temp = np.array([False] * total_pos)
    if isinstance(interval, int): # 从后往前每隔interval选上
        temp[::-interval] = True
        return temp
    else:
        temp[interval] = True
        return temp

# 功能：从Nt个候选元素中淘汰掉(Nt-N)个元素，并将其放置元素列表最末端
def fix_position(elem, interval, fixed_pos): # 输入：所有元素列表，区间中值（大概），解决了的的pos列表
    diff = np.abs(elem - interval[0]).reshape(-1, 1) # 一列
    for i in range(1, len(interval)):
        temp = np.abs(elem - interval[i]).reshape(-1, 1)
        diff = np.concatenate((diff, temp), axis=1) # 数组拼接
    diff = np.min(diff, axis=1) # 找出每行的最小值并显示最小值，一行，即找出每个元素到每个区间右值的最小距离
    modify_pos_list = pos_op(np.argsort(diff)[:len(fixed_pos)], len(elem)) # 找出需要的N个元素
    fixed_pos = pos_op(fixed_pos, len(elem))
    temp = np.logical_and(fixed_pos, modify_pos_list)
    fixed_pos = np.logical_xor(fixed_pos, temp)
    modify_pos_list = np.logical_xor(modify_pos_list, temp) # 以上几步都是为最后的交换做准备
    elem[fixed_pos], elem[modify_pos_list] = elem[modify_pos_list], elem[fixed_pos] # 将对应部分交换位置，即将淘汰的候选元素换到元素列表最后
    return elem


def count_unstable_elem_num(elem, interval, stable_dist): # 根据给定的稳定距离阈值判断元素列表中不稳定的元素个数
    diff = np.abs(elem - interval[0]).reshape(-1, 1)
    for i in range(1, len(interval)):
        temp = np.abs(elem - interval[i]).reshape(-1, 1)
        diff = np.concatenate((diff, temp), axis=1)
    diff = np.min(diff, axis=1)
    print(len(diff[diff < stable_dist]))
    # return len(diff[diff < stable_dist])


# 嵌入部分
# 根据秘密信息从r个侯选位置选出n个存放Gi中的元素，并返回存放位置下标
def position_of_the_current_group_element(message, n, m):
    if n < m:
        print('error! n < m in function position_of_the_current_group_element!')
        return []
    if n == m:
        return list(range(m))
    position = []
    while m > 0:
        k = m
        lower_bound = 1  # C(k, m)=C(m, m)=1
        pre_lower_bound = 0  # C(k-1, m)=0
        while message >= lower_bound:
            pre_lower_bound = lower_bound
            k = k + 1
            if k == n:
                break
            lower_bound = lower_bound * k // (k - m)
        position.append(k-1)
        m = m - 1
        n = k - 1
        message = message - pre_lower_bound
    return position[::-1]


# 根据秘密信息确定嵌入信息后各维度的位置
def position_after_embedding(message_seq, group_list, group_num_list): # 输入：划分好的私密信息，存储元素对应的区间编号，存储每个区间元素个数
    n = len(group_list)
    embed_position_list = np.array([-1] * n) # 记录已嵌入的元素所在区间编号
    for no, group_num in enumerate(group_num_list): # no：当前遍历区间id，group_num：区间元素个数
        m = int(group_num)
        if m == 0:
            continue
        current_embed_message = message_seq[no]
        local_position = position_of_the_current_group_element(current_embed_message, n, m) # 找出当前私密信息段对应的pos
        n = n - m # 记录剩余待嵌入空间大小
        offset = 0  # 偏移补偿
        i = 0 # pos索引
        j = 0 # 元素索引
        for pos in local_position:
            while pos != i - offset or embed_position_list[i] != -1: # 避免重复嵌入同一个位置
                if embed_position_list[i] != -1:
                    offset = offset + 1
                i = i + 1
            while group_list[j] != no:
                j = j + 1
            embed_position_list[i] = j
            i = i + 1
            j = j + 1

    return embed_position_list # pos向量中记录元素id


# 隐藏信息
def embed_message(elem, message, interval, key=-1, fix_unstable_elem=True, fixed_pos_list=None, back_capacity=False):
    capacity = 0
    
    # start_time = time.time()
    
    if len(elem.shape) == 2:
        elem = np.reshape(elem, (-1))
    if fix_unstable_elem:
        if fixed_pos_list is None:
            print('error! fixed_pos_list is None')
        elif isinstance(fixed_pos_list, int):
            if fixed_pos_list == 0:
                fix_unstable_elem = False
            else:
                fixed_pos_list = np.arange(len(elem))[-fixed_pos_list:] # 取最后几个元素的下标组成列表
    if fix_unstable_elem:
        elem = fix_position(elem, interval, fixed_pos_list) # 获取将淘汰的元素放置最后的重排后元素序列
        embed_pos = np.logical_not(pos_op(fixed_pos_list, len(elem)))
        inputs = elem[embed_pos] # 去掉淘汰的元素
        group_list, group_num_list = grouping(inputs, interval)
        
        # end_time = time.time()
        # print("Hiding-step 1:", str((end_time-start_time)*1000),"ms")
        # start_time = time.time()
        
        if back_capacity:
            message_seq, capacity = message_split_with_capacity(message, group_num_list)
        else:
            message_seq = message_split(message, group_num_list, show_capacity=True)
        embed_position_list = position_after_embedding(message_seq, group_list, group_num_list)
        
        # end_time = time.time()
        # print("Hiding-step 2:", str((end_time-start_time)*1000),"ms")
        # start_time = time.time()
        
        inputs = inputs[embed_position_list]
        elem[embed_pos] = inputs
        
        # end_time = time.time()
        # print("Hiding-step 3:", str((end_time-start_time)*1000),"ms")
        # start_time = time.time()
    else:
        inputs = elem
        group_list, group_num_list = grouping(inputs, interval)
        if back_capacity:
            message_seq, capacity = message_split_with_capacity(message, group_num_list)
        else:
            message_seq = message_split(message, group_num_list, show_capacity=True)
        embed_position_list = position_after_embedding(message_seq, group_list, group_num_list)
        elem = inputs[embed_position_list] # 将元素值替代元素编号嵌入pos，即生成latent vector z
    if key >= 0:
        elem = array_random_shuffle(elem, key) # 重排
        
    # end_time = time.time()
    # print("Hiding-step 4-1:", str((end_time-start_time)*1000),"ms")
    
    if back_capacity:
        return elem.reshape(1, -1), capacity
    else:
        return elem.reshape(1, -1)


# 根据位置提取每个分组信息
def message_in_the_current_quantization_level_element(position):
    message = 0
    m = len(position)
    k = 1
    while k <= m:
        message = message + comb(position[k-1], k)
        k = k + 1
    return message


# 校正各组元素的位置，获取各段私密信息并连接
def correct_position_before_extracting(group_list, group_num_list): # 输入：得到的元素对应区编号，每个区元素个数
    message = ''
    n = len(group_list)
    # 第一列记录当前行已有的元素数目，第二列当前偏移补偿量，后面为校正后的序列
    record_queues = np.zeros((len(group_num_list), max(group_num_list) + 2), np.int16)
    for i in range(n): # 对每一个元素遍历
        no = group_list[i] # no为初始判断的区间编号
        record_queues[no][0] = record_queues[no][0] + 1 # 划为该区间的元素个数加一
        record_queues[no][record_queues[no][0] + 1] = i - record_queues[no][1]
        record_queues[no + 1:len(group_num_list), 1] = record_queues[no + 1:len(group_num_list), 1] + 1 将后面的区间偏移量加一
    for queue in record_queues:
        local_position = queue[2:queue[0] + 2]
        current_extract_message = message_in_the_current_quantization_level_element(local_position)

        situations = comb(n, queue[0])
        bits = 0
        while situations // 2 > 0:
            situations = situations // 2
            bits += 1 # 统计该段私密信息长度
        current_extract_message = int2bool(current_extract_message, bits)

        message = message + current_extract_message
        n = n - queue[0]
    return message


# 提取信息
def extract_message(elem, interval, key=-1, fix_unstable_elem=True, fixed_pos_list=None):
#     start_time = time.time()
    if len(elem.shape) == 2:
        elem = np.reshape(elem, (-1))
    # 恢复置乱
    if key >= 0:
        elem = array_recover(elem, key)
    
#     end_time = time.time()
#     print("Extraction-step 1-2:", str((end_time-start_time)*1000),"ms")
#     start_time = time.time()
    
    if fix_unstable_elem:
        if fixed_pos_list is None:
            print('error! fixed_pos_list is None')
        elif isinstance(fixed_pos_list, int):
            if fixed_pos_list == 0:
                fix_unstable_elem = False
            else:
                fixed_pos_list = np.arange(len(elem))[-fixed_pos_list:]
    if fix_unstable_elem:
        extract_pos = np.logical_not(pos_op(fixed_pos_list, len(elem)))
        inputs = elem[extract_pos] # 去掉无用的尾端元素
        group_list, group_num_list = grouping(inputs, interval)
        message = correct_position_before_extracting(group_list, group_num_list)
#         end_time = time.time()
#         print("Extraction-step 2:", str((end_time-start_time)*1000),"ms")
        return message
    else:
        inputs = elem
        group_list, group_num_list = grouping(inputs, interval)
        message = correct_position_before_extracting(group_list, group_num_list)
#         end_time = time.time()
#         print("Extraction-step 2:", str((end_time-start_time)*1000),"ms")
        return message


if __name__ == "__main__":
    # elements = np.array([1.1, 1.2, 1.9, 0.95, 2, -0.5, -0.3, 0.5, 0.6, 2.2, 2.5, 1.5])
    # interval_list = [0, 1, 2]
    # # fixed_pos_list = [2, 3]
    # output = embed_message(elements, '001000101110', interval_list, key=-1, fixed_pos_list=2)
    # print('check1:  ', output)
    # print('check2:  ', extract_message(output, interval_list, key=-1, fixed_pos_list=2))

    # gl = np.array([2, 2, 1, 1, 3, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5, 6, 6])
    # gnl = np.array([0,2,2,3,2,7,2])
    # correct_position_before_extracting(gl, gnl)

    print(comb(10,4))
    print(position_of_the_current_group_element(41, 8, 4))
    print(message_in_the_current_quantization_level_element([1,2,4,7]))
