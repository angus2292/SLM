from transformers import AutoConfig, AutoModelForCausalLM

from .configuration_slm import SLMConfig
from .modeling_slm import SLMForCausalLM

AutoConfig.register("slm", SLMConfig)
AutoModelForCausalLM.register(SLMConfig, SLMForCausalLM)

SLMConfig.register_for_auto_class()
SLMForCausalLM.register_for_auto_class("AutoModelForCausalLM")
