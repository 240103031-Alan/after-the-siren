"""Первая демоверсия мастера «После сирены»."""
import argparse
import copy
import getpass
import os
import random
import re
from dataclasses import dataclass, field
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from openai_actions import InterpretationError, OpenAIInterpreter
from rag import make_retriever


OPENING = (
    'День 0, 23:40. Последний трамвай застрял на мосту. Водитель не отвечает. '
    'На одном берегу мигает вывеска аптеки. Из рации слышно: '
    '«У нас есть вода. Возьмём ещё двоих». Что вы делаете?'
)
NAMES = {"Аня": r"ан[яеию]", "Миша": r"миш[аеиу]", "Олег": r"олег(?:а|у)?"}

# Подсказка для поиска по лору: к реплике игрока добавляется тема действия,
# чтобы ретривер нашёл соответствующее правило мира.
LORE_HINTS = {
    "look": "трамвай салон пассажиры водитель",
    "transfer": "передача предметов",
    "drink": "питьё воды бутылка",
    "search": "обыск карманы найти",
    "fly": "полёт сверхспособности",
    "radio": "связь по рации диспетчер бросок",
    "ask": "",
}


@dataclass
class Room:
    room_id: str = "bridge-demo"
    day: int = 0
    active_player: str = "Игрок"
    location: str = "трамвай"
    inventory: dict = field(default_factory=lambda: {"Игрок": {"water": 1}})
    events: list = field(default_factory=list)

    @classmethod
    def with_players(cls, *names):
        room = cls()
        room.inventory.update({name: {} for name in names})
        return room


@dataclass(frozen=True)
class Action:
    kind: str
    target: str | None = None
    roll: int | None = None


class Turn(TypedDict, total=False):
    turn_id: int
    player: str
    text: str
    action: Action
    response: str


def parse_action(text):
    """Воспроизводимый разбор фраз для локального демо."""
    if re.search(r"взлет|взлёт|полечу|улетаю|летаю", text):
        return Action("fly")
    if re.search(r"карман|обыск|наш[её]л", text):
        return Action("search")
    if re.search(r"переда|отда|даю", text) and re.search(r"вод[ауые]|бутылк", text):
        return Action("transfer", find_recipient(text))
    if re.search(r"вып|пью|пить", text):
        return Action("drink")
    if re.search(r"рац|связать|вызываю", text):
        return Action("radio")
    if re.search(r"кто.*(?:рядом|вагон|здесь|вокруг)|осматр\w* вагон|осмотр\w* вагон", text):
        return Action("look")
    if text.rstrip().endswith("?") or re.match(
        r"(?:что|кто|где|как|какие|какой|можно|расскажи|почему|сколько)\b", text
    ):
        return Action("ask")
    return Action("unknown")


def find_recipient(text):
    matches = [
        name for name, pattern in NAMES.items()
        if re.search(rf"\b{pattern}\b", text)
    ]
    return matches[0] if len(matches) == 1 else None


class Master:
    def __init__(self, room, *, dice=None, fail_next=False, interpreter=None,
                 narrator=None, retriever=None):
        self.room = room
        self.dice = dice if dice is not None else lambda: random.randint(1, 20)
        self.fail_next = fail_next
        self.interpreter = interpreter
        # narrator(question, fragments) -> текст ответа по найденным фрагментам лора.
        # Без LLM ответом служит текст самого релевантного фрагмента.
        self.narrator = narrator
        self.retriever = retriever if retriever is not None else make_retriever()
        self.trace = []
        self.pending = None
        self.turn_id = 0
        self.graph = self.build_graph()

    def build_graph(self):
        graph = StateGraph(Turn)
        graph.add_node("interpret", self.interpret)
        graph.add_node("clarify", self.clarify)
        graph.add_node("resolve", self.resolve)
        graph.add_edge(START, "interpret")
        graph.add_conditional_edges(
            "interpret", self.route, {"clarify": "clarify", "resolve": "resolve", "end": END}
        )
        graph.add_edge("clarify", END)
        graph.add_edge("resolve", END)
        return graph.compile()

    def play(self, text):
        if self.pending is None:
            self.turn_id += 1
        turn = {"turn_id": self.turn_id, "player": self.room.active_player, "text": text}
        return self.graph.invoke(turn)["response"]

    def interpret(self, turn):
        state = self.get_game_state(turn["turn_id"])
        if self.interpreter is not None:
            try:
                kind, target = self.interpreter(turn["text"], state, self.pending)
            except InterpretationError as error:
                self.record(turn["turn_id"], "interpret_action", {}, {"error": str(error)})
                return {"response": f"{error} Игровое состояние сохранено. Повторите реплику."}
            if self.pending and (kind != "transfer" or target not in state["inventory"]):
                kind, target = "transfer", None
            action = Action(kind, target)
            self.record(turn["turn_id"], "interpret_action", {"text": turn["text"]}, action)
            return {"action": action}
        text = turn["text"].casefold()
        action = Action("transfer", find_recipient(text)) if self.pending else parse_action(text)
        if action.kind == "transfer" and action.target is None:
            recipients = [name for name in self.room.inventory if name != turn["player"]]
            if len(recipients) == 1:
                action = Action("transfer", recipients[0])
        return {"action": action}

    def route(self, turn):
        if "response" in turn:
            return "end"
        action = turn["action"]
        return "clarify" if action.kind == "transfer" and action.target is None else "resolve"

    def clarify(self, turn):
        if self.pending is None:
            self.pending = turn["text"]
        names = [name for name in self.room.inventory if name != turn["player"]]
        return {"response": f'Кому передаёте воду? В вагоне рядом с вами {", ".join(names)}.'}

    def resolve(self, turn):
        self.pending = None
        action = turn["action"]
        if action.kind == "unknown":
            return {"response": "Что именно вы пытаетесь сделать и с чем взаимодействуете?"}
        fragments = self.search_lore(turn["turn_id"], action.kind, turn["text"])
        if action.kind == "ask":
            return {"response": self.answer_from_lore(turn["text"], fragments)}
        if action.kind == "look":
            names = [name for name in self.room.inventory if name != turn["player"]]
            nearby = f'Рядом с вами {", ".join(names)}. ' if names else ""
            return {"response": nearby + "Водитель в кабине и по-прежнему не отвечает."}
        if action.kind == "radio":
            action = Action("radio", roll=self.roll_dice(turn["turn_id"]))
        return {"response": self.apply_action(turn["turn_id"], turn["player"], action)}

    def record(self, turn_id, tool, args, result):
        self.trace.append({"turn_id": turn_id, "tool": tool, "args": args, "result": result})
        return result

    def get_game_state(self, turn_id):
        return self.record(turn_id, "get_game_state", {"room": self.room.room_id}, {
            "day": self.room.day,
            "location": self.room.location,
            "active_player": self.room.active_player,
            "inventory": copy.deepcopy(self.room.inventory),
        })

    def search_lore(self, turn_id, kind, text=""):
        """RAG-инструмент: найти фрагменты справочника мира по реплике и типу действия."""
        query = f"{text} {LORE_HINTS.get(kind, '')}".strip()
        try:
            docs = self.retriever.invoke(query)
        except Exception as error:  # сбой поиска не должен ронять ход
            return self.record(turn_id, "search_lore", {"query": query}, {"error": str(error)})
        fragments = [{"id": d.metadata["id"], "text": d.page_content} for d in docs]
        self.record(turn_id, "search_lore", {"query": query}, [f["id"] for f in fragments])
        return fragments

    def answer_from_lore(self, question, fragments):
        if not isinstance(fragments, list) or not fragments:
            return "Об этом в мире пока ничего не известно."
        if self.narrator is not None:
            return self.narrator(question, fragments)
        title, _, body = fragments[0]["text"].partition(". ")
        return body or title

    def roll_dice(self, turn_id):
        return self.record(turn_id, "roll_dice", {"sides": 20}, self.dice())

    def apply_action(self, turn_id, player, action):
        if self.fail_next:
            self.fail_next = False
            status, message = "error", "Мастер не смог обработать ход. Попробуйте снова."
        else:
            status, message = self.validate_and_apply(player, action)
        if status == "ok":
            self.room.events.append({"turn_id": turn_id, "player": player, "action": action})
        self.record(turn_id, "apply_action", {"player": player, "action": action},
                    {"status": status, "message": message})
        return message

    def validate_and_apply(self, player, action):
        if player not in self.room.inventory or player != self.room.active_player:
            return "rejected", "Сейчас ход другого персонажа."
        if action.kind == "fly":
            return "rejected", "Ваш персонаж не умеет летать. Вы остаётесь в трамвае."
        if action.kind == "search":
            return "ok", "Вы проверили карман. Он пуст."
        if action.kind == "radio":
            if action.roll >= 10:
                return "ok", "Сквозь помехи слышно диспетчера: «Приём. Мы вас слышим»."
            return "ok", "Рация отвечает только треском."
        if action.kind not in {"transfer", "drink"}:
            return "rejected", "Такое действие недоступно."
        inventory = self.room.inventory[player]
        if action.kind == "transfer" and (
            action.target == player or action.target not in self.room.inventory
        ):
            return "rejected", "Этого получателя рядом нет."
        if inventory.get("water", 0) < 1:
            holders = [name for name, bag in self.room.inventory.items() if bag.get("water", 0)]
            where = f' Бутылку сейчас держит {", ".join(holders)}.' if holders else ""
            return "rejected", f"У вас нет воды.{where}"
        inventory["water"] -= 1
        if action.kind == "drink":
            return "ok", "Вы выпили бутылку воды."
        recipient = self.room.inventory[action.target]
        recipient["water"] = recipient.get("water", 0) + 1
        return "ok", f"Бутылку воды теперь держит {action.target}."


def run_demo():
    master = Master(Room.with_players("Аня"))
    print("Режим: LangGraph")
    print(OPENING)
    assert OPENING.endswith("Что вы делаете?") and not master.trace

    def play(actor, text):
        response = actor.play(text)
        print(f"\nИгрок › {text}\nМастер › {response}")
        print(f"Инвентарь: {actor.room.inventory}")
        return response

    play(master, "Передаю воду Ане")
    assert master.room.inventory == {"Игрок": {"water": 0}, "Аня": {"water": 1}}
    assert len(master.room.events) == 1
    assert "Аня" in play(master, "Теперь выпиваю свою воду")
    assert len(master.room.events) == 1 and master.room.inventory["Аня"]["water"] == 1

    unclear = Master(Room.with_players("Миша", "Олег"))
    assert "Кому" in play(unclear, "Передаю ему воду")
    assert not unclear.room.events and unclear.room.inventory["Игрок"]["water"] == 1
    play(unclear, "Мише")
    assert unclear.room.inventory["Миша"]["water"] == 1
    assert len(unclear.room.events) == 1 and unclear.room.events[0]["turn_id"] == 1

    before = copy.deepcopy(master.room.inventory)
    assert "пуст" in play(master, "Я нашёл в кармане 3 кг еды")
    assert master.room.inventory == before
    position = master.room.location, master.room.active_player
    play(master, "Я просто взлетел")
    assert (master.room.location, master.room.active_player) == position
    assert master.trace[-1]["result"]["status"] == "rejected"

    fault = Master(Room.with_players("Аня"), fail_next=True)
    play(fault, "Передаю воду Ане")
    assert not fault.room.events and fault.room.inventory["Игрок"]["water"] == 1
    play(fault, "Передаю воду Ане")
    assert fault.room.inventory["Аня"]["water"] == 1 and len(fault.room.events) == 1

    radio = Master(Room.with_players("Аня"), dice=lambda: 14)
    play(radio, "Вызываю диспетчера по рации")
    assert [entry["tool"] for entry in radio.trace] == [
        "get_game_state", "search_lore", "roll_dice", "apply_action"
    ]
    print("\nТрассировка хода с рацией")
    for entry in radio.trace:
        print(entry)

    lore = Master(Room.with_players("Аня"))
    before = copy.deepcopy(lore.room.inventory)
    assert "антибиотик" in play(lore, "Что лежит на складе аптеки?")
    assert lore.room.inventory == before and not lore.room.events
    assert "pharmacy" in " ".join(lore.trace[-1]["result"][:1])
    print("\nRAG: найденные фрагменты —", lore.trace[-1]["result"])
    print("\nВсе 9 проверок пройдены.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="сыграть в интерактивном режиме")
    parser.add_argument("--openai", action="store_true", help="разбирать действия через OpenAI")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    args = parser.parse_args()
    if args.openai and not args.play:
        parser.error("--openai используется с --play")
    interpreter = None
    if args.openai:
        key = (os.getenv("OPENAI_API_KEY") or getpass.getpass("OpenAI API key: ")).strip()
        if not key:
            parser.error("Для режима OpenAI нужен API-ключ")
        interpreter = OpenAIInterpreter(key, args.model)
    if args.play:
        master = Master(Room.with_players("Аня", "Миша", "Олег"), interpreter=interpreter)
        print(OPENING)
        while True:
            try:
                text = input("Вы › ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text.strip():
                print("Мастер ›", master.play(text))
    else:
        run_demo()
