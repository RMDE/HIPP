import numpy as np
import time


def comb(sub_n, up_m):
    if sub_n < up_m or up_m == 0:
        return 0
    return np.math.factorial(sub_n)//np.math.factorial(up_m)//np.math.factorial(sub_n-up_m)


def bool2int(x):
    y = 0
    for i, j in enumerate(x):
        if j == '1':
            y += 1 << i
    return y


def int2bool(x, length=-1):
    if length == 0:
        return ''
    y = bin(x)[2:]
    y = y[::-1]
    if length > len(y):
        y = y + '0' * (length - len(y))
    return y


# 根据密钥生成随机序列
def random_sequence(n, key):
    sequence = np.array(range(n))
    np.random.seed(key)
    current_index = n - 1
    while current_index:
        to_index = np.math.floor(np.random.rand()*current_index)
        temp = sequence[current_index]
        sequence[current_index] = sequence[to_index]
        sequence[to_index] = temp
        current_index = current_index - 1
    return sequence


# 序列置乱
def array_random_shuffle(array, key):
    if isinstance(array, list):
        array = np.array(array)
    sequence = random_sequence(len(array), key)
    return array[sequence]


# 序列恢复
def array_recover(array, key):
    if isinstance(array, list):
        array = np.array(array)
    sequence = random_sequence(len(array), key)
    sequence = np.argsort(sequence)
    return array[sequence]


def grouping(elem, interval):
    if len(elem.shape) != 1:
        elem = elem.reshape(-1)
    group_list = np.zeros(len(elem), np.int16)
    group_num_list = np.zeros(len(interval) + 1, np.int16)
    pre_interval = -np.Inf
    for i, each_interval in enumerate(interval):
        cur_group_pos = np.logical_and(elem > pre_interval, elem <= each_interval)
        group_list[cur_group_pos] = i
        group_num_list[i] = len(group_list[cur_group_pos])
        pre_interval = each_interval
    fin_group_pos = elem > pre_interval
    group_list[fin_group_pos] = len(interval)
    group_num_list[len(interval)] = len(group_list[fin_group_pos])
    return group_list, group_num_list


def message_split(message, group_num_list, show_capacity=False):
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
        if show_capacity:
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
    if show_capacity:
        print('capacity:', capacity, 'bits')
    return message_seq


def message_split_with_capacity(message, group_num_list):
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


def pos_op(interval, total_pos):
    temp = np.array([False] * total_pos)
    if isinstance(interval, int):
        temp[::-interval] = True
        return temp
    else:
        temp[interval] = True
        return temp


def fix_position(elem, interval, fixed_pos):
    diff = np.abs(elem - interval[0]).reshape(-1, 1)
    for i in range(1, len(interval)):
        temp = np.abs(elem - interval[i]).reshape(-1, 1)
        diff = np.concatenate((diff, temp), axis=1)
    diff = np.min(diff, axis=1)
    modify_pos_list = pos_op(np.argsort(diff)[:len(fixed_pos)], len(elem))
    fixed_pos = pos_op(fixed_pos, len(elem))
    temp = np.logical_and(fixed_pos, modify_pos_list)
    fixed_pos = np.logical_xor(fixed_pos, temp)
    modify_pos_list = np.logical_xor(modify_pos_list, temp)
    elem[fixed_pos], elem[modify_pos_list] = elem[modify_pos_list], elem[fixed_pos]
    return elem


def count_unstable_elem_num(elem, interval, stable_dist):
    diff = np.abs(elem - interval[0]).reshape(-1, 1)
    for i in range(1, len(interval)):
        temp = np.abs(elem - interval[i]).reshape(-1, 1)
        diff = np.concatenate((diff, temp), axis=1)
    diff = np.min(diff, axis=1)
    print(len(diff[diff < stable_dist]))
    # return len(diff[diff < stable_dist])


# 嵌入部分
# 根据秘密信息从n个里面选m个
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
def position_after_embedding(message_seq, group_list, group_num_list):
    n = len(group_list)
    embed_position_list = np.array([-1] * n)
    for no, group_num in enumerate(group_num_list):
        m = int(group_num)
        if m == 0:
            continue
        current_embed_message = message_seq[no]
        local_position = position_of_the_current_group_element(current_embed_message, n, m)
        n = n - m
        offset = 0  # 偏移补偿
        i = 0
        j = 0
        for pos in local_position:
            while pos != i - offset or embed_position_list[i] != -1:
                if embed_position_list[i] != -1:
                    offset = offset + 1
                i = i + 1
            while group_list[j] != no:
                j = j + 1
            embed_position_list[i] = j
            i = i + 1
            j = j + 1

    return embed_position_list


# 隐藏信息
def embed_message(elem, message, interval, key=-1, fix_unstable_elem=True, fixed_pos_list=None, back_capacity=False):
    capacity = 0
    
#     start_time = time.time()
    
    if len(elem.shape) == 2:
        elem = np.reshape(elem, (-1))
    if fix_unstable_elem:
        if fixed_pos_list is None:
            print('error! fixed_pos_list is None')
        elif isinstance(fixed_pos_list, int):
            if fixed_pos_list == 0:
                fix_unstable_elem = False
            else:
                fixed_pos_list = np.arange(len(elem))[-fixed_pos_list:]
    if fix_unstable_elem:
        elem = fix_position(elem, interval, fixed_pos_list)
        embed_pos = np.logical_not(pos_op(fixed_pos_list, len(elem)))
        inputs = elem[embed_pos]
        group_list, group_num_list = grouping(inputs, interval)
        
#         end_time = time.time()
#         print("Hiding-step 1:", str((end_time-start_time)*1000),"ms")
#         start_time = time.time()
        
        if back_capacity:
            message_seq, capacity = message_split_with_capacity(message, group_num_list)
        else:
            message_seq = message_split(message, group_num_list, show_capacity=True)
        embed_position_list = position_after_embedding(message_seq, group_list, group_num_list)
        
#         end_time = time.time()
#         print("Hiding-step 2:", str((end_time-start_time)*1000),"ms")
#         start_time = time.time()
        
        inputs = inputs[embed_position_list]
        elem[embed_pos] = inputs
        
#         end_time = time.time()
#         print("Hiding-step 3:", str((end_time-start_time)*1000),"ms")
#         start_time = time.time()
    else:
        inputs = elem
        group_list, group_num_list = grouping(inputs, interval)
        if back_capacity:
            message_seq, capacity = message_split_with_capacity(message, group_num_list)
        else:
            message_seq = message_split(message, group_num_list, show_capacity=True)
        embed_position_list = position_after_embedding(message_seq, group_list, group_num_list)
        elem = inputs[embed_position_list]
    # 置乱
    if key >= 0:
        elem = array_random_shuffle(elem, key)
        
#     end_time = time.time()
#     print("Hiding-step 4-1:", str((end_time-start_time)*1000),"ms")
    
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


# 校正各组元素的位置
def correct_position_before_extracting(group_list, group_num_list):
    message = ''
    n = len(group_list)
    # 第一列记录当前行已有的元素数目，第二列当前偏移补偿量，后面为校正后的序列
    record_queues = np.zeros((len(group_num_list), max(group_num_list) + 2), np.int16)
    for i in range(n):
        no = group_list[i]
        record_queues[no][0] = record_queues[no][0] + 1
        record_queues[no][record_queues[no][0] + 1] = i - record_queues[no][1]
        record_queues[no + 1:len(group_num_list), 1] = record_queues[no + 1:len(group_num_list), 1] + 1
    for queue in record_queues:
        local_position = queue[2:queue[0] + 2]
        current_extract_message = message_in_the_current_quantization_level_element(local_position)

        situations = comb(n, queue[0])
        bits = 0
        while situations // 2 > 0:
            situations = situations // 2
            bits += 1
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
        inputs = elem[extract_pos]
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
