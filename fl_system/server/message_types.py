from enum import Enum

class MessageType(Enum):
    MODEL_UPDATE = 'model_update'
    MODEL_CHUNK = 'model_chunk'
    MODEL_CHUNK_ACK = 'model_chunk_ack'
    MODEL_UPDATE_ACK = 'model_update_ack'
    MODEL_UPDATE_PROCESSED = 'model_update_processed'
    ERROR = 'error'