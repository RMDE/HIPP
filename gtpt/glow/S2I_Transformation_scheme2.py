import numpy as np
import time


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

# 将每组淘汰的元素置后,淘汰Gi中与Gi-1和Gi+1中所有元素距离最小的元素
def fix_position_in_each_group(grouping_elem_info, each_group_fixed_num): # 输入：记录各个组内元素值，每组淘汰元素个数 
    if each_group_fixed_num <= 0:
        return grouping_elem_info
    for i in range(len(grouping_elem_info)-2):
        diff_forward = (grouping_elem_info[i+1] - grouping_elem_info[i, -each_group_fixed_num-1]).reshape(-1, 1)
        diff_back = (grouping_elem_info[i+2, 0] - grouping_elem_info[i+1]).reshape(-1, 1)
        diff = np.concatenate((diff_forward, diff_back), axis=1)
        diff = np.min(diff, axis=1)
        diff_sort = np.argsort(diff)[:each_group_fixed_num]
        move_pos = diff_sort[diff_sort < each_group_fixed_num]
        if len(move_pos) == 0:
            continue
        grouping_elem_info[i+1] = np.concatenate((grouping_elem_info[i+1, move_pos[-1] + 1:],
                                                  grouping_elem_info[i+1, :move_pos[-1] + 1]))
    grouping_elem_info[-1] = np.concatenate((grouping_elem_info[-1, each_group_fixed_num:],
                                             grouping_elem_info[-1, :each_group_fixed_num]))
    return grouping_elem_info


def grouping(elem, group_num): # 将元素进行分组，并将多余元素另存
    redundant_pos_num = len(elem) % group_num # 多余的元素个数
    each_group_total_num = len(elem) // group_num # 每个Gi内元素个数
    sort_elem = np.sort(elem) # 从小到大排序
    grouping_elem_info = np.zeros((group_num, each_group_total_num), np.float32)
    redundant_elem_info = np.zeros(redundant_pos_num, np.float32)
    p = 0
    for i in range(group_num):
        grouping_elem_info[i] = sort_elem[p:p+each_group_total_num]
        p = p + each_group_total_num
        if redundant_pos_num > 0:
            redundant_elem_info[redundant_pos_num-1] = sort_elem[p]
            redundant_pos_num -= 1
            p += 1
    return grouping_elem_info, redundant_elem_info


def message_split(message, group_num, elem_num_of_each_group): # 将私密信息划分转化为位置信息
    total_seq_num = group_num * elem_num_of_each_group
    message_seq = [0] * total_seq_num
    capacity = 0

    message_p = 0
    count = 0
    for i in range(group_num, 1, -1):
        bits = 0
        temp = i
        while temp // 2 > 0:
            temp = temp // 2
            bits = bits + 1
        capacity += bits * elem_num_of_each_group # 前者表明还剩下几个位置供私密信息映射，后者表明一共有几段
        for j in range(elem_num_of_each_group):
            if message_p < len(message):
                message_seq[count] = bool2int(message[message_p:message_p + bits])
                message_p += bits
            elif message_p < len(message) + bits:
                message_seq[count] = bool2int(message[message_p:])
                message_p += bits
            else:
                message_seq[count] = 0
            count += 1
    return message_seq, capacity


def position_arrangement(message_seq, grouping_elem_info): # 根据私密信息段对元素位置进行排列
    group_num = len(grouping_elem_info)
    elem_num_of_each_group = len(grouping_elem_info[0])

    embed_array = np.full((elem_num_of_each_group, group_num), np.nan)
    message_p = 0
    for i in range(group_num):
        for j in range(elem_num_of_each_group):
            message = message_seq[message_p]
            message_p += 1
            current_selected_pos = 0
            while message > 0 or not np.isnan(embed_array[j, current_selected_pos]):
                if np.isnan(embed_array[j, current_selected_pos]):
                    message -= 1
                current_selected_pos += 1
            embed_array[j, current_selected_pos] = grouping_elem_info[i, j]
    return embed_array.reshape(-1)


# 隐藏信息
def embed_message(elem, message, group_num=2, key=-1, fixed_pos_list=None):
    # start_time = time.time()
    
    if len(elem.shape) == 2:
        elem = np.reshape(elem, (-1))
    if group_num < 2 or group_num > len(elem):
        print('Grouping error...')
        return elem.reshape(1, -1), 0
    if fixed_pos_list is None:
        print('warning! fixed_pos_list is None')
        fixed_pos_list = 0
    if isinstance(fixed_pos_list, int):
        if fixed_pos_list == 0:
            fixed_pos_list = []
        else:
            fixed_pos_list = list(range(len(elem)))[-fixed_pos_list:]

    redundant_pos_num = len(elem) % group_num
    if (len(fixed_pos_list) - redundant_pos_num) % group_num != 0:
        print('warning! group_num less than expect')
        add_pos_num = group_num - (len(fixed_pos_list) - redundant_pos_num) % group_num
        fixed_pos_list += [0] * add_pos_num
        final_pos_without_fixed = len(elem) - 1
        temp = len(fixed_pos_list) - add_pos_num - 1
        while add_pos_num > 0:
            while final_pos_without_fixed == fixed_pos_list[temp]:
                fixed_pos_list[temp+add_pos_num] = final_pos_without_fixed
                final_pos_without_fixed -= 1
                temp -= 1
            fixed_pos_list[temp+add_pos_num] = final_pos_without_fixed
            add_pos_num -= 1
            final_pos_without_fixed -= 1
    each_group_fixed_num = (len(fixed_pos_list) - redundant_pos_num) // group_num

    grouping_elem_info, redundant_elem_info = grouping(elem, group_num)
    grouping_elem_info = fix_position_in_each_group(grouping_elem_info, each_group_fixed_num)

    if each_group_fixed_num != 0:
        fixed_elem_info = np.concatenate(
            (redundant_elem_info, grouping_elem_info[:, -each_group_fixed_num:].reshape(-1)))
        grouping_elem_info = grouping_elem_info[:, :-each_group_fixed_num]
    else:
        fixed_elem_info = redundant_elem_info
    # print('len(elem):', len(elem), 'group_num:', group_num, 'each_group_fixed_num', each_group_fixed_num)
    elem_num_of_each_group = len(elem) // group_num - each_group_fixed_num
    # print('message:', message, 'group_num:', group_num, 'elem_num_of_each_group', elem_num_of_each_group)
    
    # end_time = time.time()
    # print("Hiding-step 1:", str((end_time-start_time)*1000),"ms")
    # start_time = time.time()
    
    message_seq, capacity = message_split(message, group_num, elem_num_of_each_group)
    # print('message_seq in embed: ', message_seq)

    embed_pos_list = np.full(len(elem), True, np.bool)
    embed_pos_list[fixed_pos_list] = False
    elem[embed_pos_list] = position_arrangement(message_seq, grouping_elem_info)
    
    # end_time = time.time()
    # print("Hiding-step 2:", str((end_time-start_time)*1000),"ms")
    # start_time = time.time()
    
    elem[fixed_pos_list] = fixed_elem_info
    
    # end_time = time.time()
    # print("Hiding-step 3:", str((end_time-start_time)*1000),"ms")
    # start_time = time.time()
    
    # 置乱
    if key >= 0:
        elem = array_random_shuffle(elem, key)
    
    # end_time = time.time()
    # print("Hiding-step 4-1:", str((end_time-start_time)*1000),"ms")
    
    return elem.reshape(1, -1), capacity

# 从z获取私密信息
def get_message_from_group(elem, group_num):
    group_num = int(group_num)
    if len(elem) % group_num != 0:
        print('error in get_message_from_group()')
        return ''
    elem_num_of_each_group = int(len(elem) // group_num)
    elem = elem.reshape(elem_num_of_each_group, group_num)
    argsort_elem = np.argsort(elem)
    message = ''
    for i in range(group_num):
        bits = 0
        temp = group_num - i
        while temp // 2 > 0:
            temp = temp // 2
            bits = bits + 1
        for j in range(elem_num_of_each_group):
            if i == 0:
                current_extract_message = argsort_elem[j, i]
            else:
                temp = argsort_elem[j, :i]
                current_extract_message = argsort_elem[j, i] - len(temp[temp < argsort_elem[j, i]])
            message += int2bool(current_extract_message, bits)
    return message


def extract_message(elem, group_num=2, key=-1, fixed_pos_list=None):
    # start_time = time.time()
    if len(elem.shape) == 2:
        elem = np.reshape(elem, (-1))
    if group_num < 2 or group_num > len(elem):
        print('Grouping error...')
        return elem.reshape(1, -1), 0

    # 恢复置乱
    if key >= 0:
        elem = array_recover(elem, key)
    
    # end_time = time.time()
    # print("Extraction-step 1-2:", str((end_time-start_time)*1000),"ms")
    # start_time = time.time()

    if fixed_pos_list is None:
        print('warning! fixed_pos_list is None')
        fixed_pos_list = 0
    if isinstance(fixed_pos_list, int):
        if fixed_pos_list == 0:
            fixed_pos_list = []
        else:
            fixed_pos_list = list(range(len(elem)))[-fixed_pos_list:]

    redundant_pos_num = len(elem) % group_num
    if (len(fixed_pos_list) - redundant_pos_num) % group_num != 0:
        print('warning! group_num less than expect')
        add_pos_num = group_num - (len(fixed_pos_list) - redundant_pos_num) % group_num
        fixed_pos_list += [0] * add_pos_num
        final_pos_without_fixed = len(elem) - 1
        temp = len(fixed_pos_list) - add_pos_num - 1
        while add_pos_num > 0:
            while final_pos_without_fixed == fixed_pos_list[temp]:
                fixed_pos_list[temp + add_pos_num] = final_pos_without_fixed
                final_pos_without_fixed -= 1
                temp -= 1
            fixed_pos_list[temp + add_pos_num] = final_pos_without_fixed
            add_pos_num -= 1
            final_pos_without_fixed -= 1

    embed_pos_list = np.full(len(elem), True, np.bool)
    embed_pos_list[fixed_pos_list] = False
    
    result = get_message_from_group(elem[embed_pos_list], group_num)
    
    # end_time = time.time()
    # print("Extraction-step 2:", str((end_time-start_time)*1000),"ms")
    return result


if __name__ == "__main__":
    # elements = np.array([1.1, 1.2, 1.9, 0.95, 2, -0.5, -0.3, 0.5, 0.6, 2.2, 2.5, 1.5])
    elements = np.array([1.1, 1.2, 1.9, 0.95, 2, 0.7, 0.9, 0.5, 0.6, 2.2, 2.5, 1.5])
    em_elements, cap = embed_message(elements, '01001010111001010101111001010', key=-1, group_num=4, fixed_pos_list=1)
    print(em_elements)
    ex_message = get_message_from_group(em_elements, group_num=4)
    print(ex_message)
    ex_message = extract_message(em_elements, group_num=4, key=-1, fixed_pos_list=1)
    print(ex_message)
    # print(message_split('010101010101010101011111111111',4,196))
