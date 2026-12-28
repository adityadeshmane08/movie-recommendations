"""Create a SYNTHETIC movie dataset (all titles, plots and ratings are invented)."""
import random

import pandas as pd

GENRES = {
 "Action": (["soldier", "bodyguard", "mercenary"], ["stop a bomb plot", "rescue hostages", "take down an arms dealer"], ["explosive chase", "gunfight", "combat mission"]),
 "Comedy": (["waiter", "failed comedian", "clumsy groom"], ["survive a chaotic wedding", "fake a new identity", "win a silly contest"], ["hilarious mix up", "awkward prank", "funny disaster"]),
 "Drama": (["teacher", "widowed father", "young nurse"], ["rebuild a broken family", "face a painful past", "save the family farm"], ["emotional struggle", "quiet sacrifice", "bitter argument"]),
 "Horror": (["babysitter", "caretaker", "paranormal writer"], ["escape a haunted house", "break an ancient curse", "survive the night"], ["terrifying ghost", "bloody ritual", "evil presence"]),
 "Romance": (["florist", "lonely architect", "travelling singer"], ["win back a lost love", "choose between two hearts", "keep a long distance promise"], ["tender romance", "secret love letter", "first kiss"]),
 "Science Fiction": (["astronaut", "robotics engineer", "time traveller"], ["save a space colony", "control a rogue machine", "repair the timeline"], ["alien signal", "distant planet", "artificial intelligence"]),
 "Thriller": (["detective", "journalist", "lawyer"], ["catch a serial killer", "expose a conspiracy", "find a missing witness"], ["deadly secret", "tense investigation", "hidden evidence"]),
 "Fantasy": (["apprentice wizard", "exiled princess", "village orphan"], ["reclaim a stolen throne", "find a magic relic", "defeat a dark sorcerer"], ["dragon", "enchanted forest", "forgotten prophecy"]),
}
PLACES = ["Mumbai", "a coastal town", "a mountain village", "London", "a desert outpost", "a crowded city"]
FIRST = ["Silent", "Crimson", "Last", "Broken", "Golden", "Hidden", "Midnight", "Distant", "Falling", "Burning", "Frozen", "Lost", "Rising", "Hollow", "Electric", "Paper", "Iron", "Velvet", "Wild", "Second"]
LAST = ["Horizon", "River", "Promise", "Shadow", "Garden", "Signal", "Empire", "Letter", "Harbor", "Echo", "Crown", "Road", "Winter", "Flame", "Orbit", "Window", "Kingdom", "Storm", "Mirror", "Journey", "Tide", "Code", "Lantern", "Summer", "Frontier", "Secret", "Dream", "Bridge", "Sky", "Station", "Verdict", "Dawn"]


def main():
    random.seed(42)
    titles = random.sample([f"{a} {b}" for a in FIRST for b in LAST], 600)
    rows = []
    for i, title in enumerate(titles, 1):
        picked = random.sample(list(GENRES), random.choice([1, 2, 2]))
        hero, goal, _ = (random.choice(x) for x in GENRES[picked[0]])
        detail = random.choice(GENRES[picked[-1]][2])
        twist = random.choice(GENRES[picked[0]][2])
        overview = (f"In {random.choice(PLACES)}, the {hero} must {goal}. "
                    f"Along the way a {detail} and a {twist} change everything.")
        rows.append([i, title, "|".join(picked), overview,
                     round(random.uniform(3.5, 9.0), 1), random.randint(1980, 2026)])
    # Deliberate dirty rows so the cleaning step has work to do
    for row in random.sample(rows, 15):
        rows.append(row.copy())
    for n in range(15):
        bad = [601 + n, f"Untitled Draft {n}", "Drama", "", 5.0, 2000]
        rows.append(bad)
    columns = ["movie_id", "title", "genre", "overview", "rating", "release_year"]
    pd.DataFrame(rows, columns=columns).to_csv("data/movies.csv", index=False)
    print("Wrote", len(rows), "rows to data/movies.csv")


if __name__ == "__main__":
    main()
