import unittest
from collections import OrderedDict

from torch import nn

from awq.utils.module import set_op_by_name


class SetOpByNameTest(unittest.TestCase):
    def test_numeric_module_dict_key(self):
        layer = nn.ModuleDict({"01": nn.Sequential(nn.Linear(2, 2))})
        replacement = nn.Identity()
        set_op_by_name(layer, "01.0", replacement)
        self.assertIs(layer["01"][0], replacement)

    def test_numeric_name_is_not_a_position(self):
        first = nn.Sequential(nn.Linear(2, 2))
        second = nn.Sequential(nn.Linear(2, 2))
        layer = nn.Sequential(OrderedDict([("1", first), ("0", second)]))
        original = second[0]
        replacement = nn.Identity()
        set_op_by_name(layer, "1.0", replacement)
        self.assertIs(first[0], replacement)
        self.assertIs(second[0], original)

    def test_module_list_and_direct_child(self):
        layer = nn.ModuleList([nn.Sequential(nn.Linear(2, 2))])
        replacement = nn.Identity()
        set_op_by_name(layer, "0.0", replacement)
        self.assertIs(layer[0][0], replacement)
        set_op_by_name(layer, "0", replacement)
        self.assertIs(layer[0], replacement)
