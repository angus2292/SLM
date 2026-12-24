import torch

def interleave_codec_frames(stream_tokens):
    if len(stream_tokens) == 8:
        stream_tokens = stream_tokens[:-1]
    output = []
    for i in range(7):
        stream_tokens[i] = stream_tokens[i][i + 1 :]
    for i in range(len(stream_tokens[-1])):
        output.append("#")
        for j in range(7):
            output.append(stream_tokens[j][i])
    return output

def frames_to_snac_codes(frame_tokens, device=None):
    """Reconstructs the list of tensors from the flattened output."""

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _frame_width(tokens):
        try:
            # Find the index of the first '#'
            first_index = tokens.index("#")
            # Find the index of the second '#' after the first
            second_index = tokens.index("#", first_index + 1)
            # Count the elements between the two indices
            return second_index - first_index - 1
        except ValueError:
            # Handle the case where there aren't enough '#' symbols
            return "List does not contain two '#' symbols"

    def _drop_until_first_marker(tokens):
        try:
            # Find the index of the first '#'
            first_hash_index = tokens.index("#")
            # Return the list starting from the first '#'
            return tokens[first_hash_index:]
        except ValueError:
            # Handle the case where there is no '#'
            return "List does not contain the symbol '#'"

    def _as_row_tensor(values):
        # Convert the list to a torch tensor
        tensor = torch.tensor(values)
        # Reshape the tensor to have size (1, n)
        tensor = tensor.unsqueeze(0)
        return tensor

    frame_tokens = _drop_until_first_marker(frame_tokens)
    codes = []
    # SNAC's hierarchical codebooks: level 0 is coarsest (1 code/frame), each
    # deeper level doubles temporal resolution (2, 4, 8 codes/frame).
    level0 = []
    level1 = []
    level2 = []
    level3 = []

    frame_width = _frame_width(frame_tokens)
    if frame_width == 7:
        for i in range(0, len(frame_tokens), 8):
            level0.append(frame_tokens[i + 1])
            level1.append(frame_tokens[i + 2])
            level2.append(frame_tokens[i + 3])
            level2.append(frame_tokens[i + 4])

            level1.append(frame_tokens[i + 5])
            level2.append(frame_tokens[i + 6])
            level2.append(frame_tokens[i + 7])
            codes = [
                _as_row_tensor(level0).to(device),
                _as_row_tensor(level1).to(device),
                _as_row_tensor(level2).to(device),
            ]

    if frame_width == 15:
        for i in range(0, len(frame_tokens), 16):
            level0.append(frame_tokens[i + 1])
            level1.append(frame_tokens[i + 2])
            level2.append(frame_tokens[i + 3])
            level3.append(frame_tokens[i + 4])
            level3.append(frame_tokens[i + 5])
            level2.append(frame_tokens[i + 6])
            level3.append(frame_tokens[i + 7])
            level3.append(frame_tokens[i + 8])

            level1.append(frame_tokens[i + 9])
            level2.append(frame_tokens[i + 10])
            level3.append(frame_tokens[i + 11])
            level3.append(frame_tokens[i + 12])
            level2.append(frame_tokens[i + 13])
            level3.append(frame_tokens[i + 14])
            level3.append(frame_tokens[i + 15])

            codes = [
                _as_row_tensor(level0).to(device),
                _as_row_tensor(level1).to(device),
                _as_row_tensor(level2).to(device),
                _as_row_tensor(level3).to(device),
            ]

    return codes