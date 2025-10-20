# core/memory.py

from collections import deque
import json
import os

class ConversationMemory:
    def __init__(self, max_length=10, memory_file="conversation_memory.json"):
        """
        Simple conversation memory using a deque and optional file persistence.
        Args:
            max_length: Number of previous interactions to store
            memory_file: File path for saving conversation history
        """
        self.max_length = max_length
        self.memory_file = memory_file
        self.memory = deque(maxlen=max_length)
        
        if os.path.exists(memory_file):
            self.load_memory()

    def add(self, role, content):
        """
        Add a new message to memory.
        role: 'user', 'assistant', 'researcher', 'critic', etc.
        """
        self.memory.append({"role": role, "content": content})
        self.save_memory()

    def get_context(self):
        """Return concatenated context for prompts."""
        return "\n".join([f"{m['role']}: {m['content']}" for m in self.memory])

    def save_memory(self):
        """Persist conversation history to file."""
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(list(self.memory), f, indent=2)

    def load_memory(self):
        """Load existing memory from file."""
        try:
            with open(self.memory_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.memory = deque(data, maxlen=self.max_length)
        except Exception:
            self.memory = deque(maxlen=self.max_length)

    def clear(self):
        """Clear memory entirely."""
        self.memory.clear()
        if os.path.exists(self.memory_file):
            os.remove(self.memory_file)
