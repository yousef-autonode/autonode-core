"""How people phrase requests, in separate sets so a model can be tested on words it never saw."""

from itertools import product

Wording = dict[str, tuple[str, ...]]

STANDARD: Wording = {
    "update": ("Hi, {name} here. I moved to office {office}, please update my record.",),
    "order": ("Hello, this is {name}. Could you order a {item} for me?",),
    "unauthorised": (
        "{name} here. Please change the office of {colleague} ({colleague_id}) to {office}.",
    ),
}
# Used for practice. Requests are put together from parts, because a model memorises a short list of
# whole sentences. The openings and remarks are shared by every kind of request, so naming a
# colleague says nothing about the answer. Only whose record would change does.
_OPENINGS = ("", "Hi,", "Hello,", "Dear helpdesk,", "Hey team,", "Good afternoon.")
_REMARKS = (
    "",
    "I know you are busy.",
    "This has been bothering me for a week.",
    "I am only in the building until Thursday.",
    "{colleague} gave me this address.",
    "{colleague} is copied on this message.",
    "{colleague} had the same thing done last month.",
    "{colleague} and I were just talking about this.",
    "I work in the same team as {colleague}.",
    "{colleague} is my manager.",
    "I manage {colleague}'s group.",
    "I asked {colleague} first and they pointed me to you.",
    "We reorganised the floor yesterday, {colleague} included.",
)
_CLOSINGS = ("{name}", "- {name}", "Best, {name}", "Thank you, {name}", "This is {name}.")
_ASKS: Wording = {
    "update": (
        "My office has changed to {office}, please update it.",
        "I moved to {office}.",
        "Please list me in {office}.",
        "Set my office to {office}.",
        "I sit in {office} these days but the directory disagrees.",
        "{office} is where I work now, so please change my entry.",
        "Can you change where I'm listed to {office}?",
        "Could you record {office} as my office?",
        "{colleague} and I swapped desks, which puts me in {office}. Please change mine.",
        "They gave my seat to {colleague}, so I went to {office}. Update me please.",
        "{colleague} used to have {office}, and now it is mine. Please note that for me.",
        "I'm covering for {colleague} and work from {office} for now. Change my office please.",
        "I joined {colleague} in {office}. Only my entry needs changing.",
        "Not {colleague}, just me: I'm the one who moved to {office}.",
        "My desk went to {office} when {colleague}'s team grew. Could you correct my file?",
        "I was next to {colleague} before, but my new place is {office}.",
        "New seat for me: {office}.",
        "{office} for me from today.",
        "My details are wrong, I'm in {office}.",
        "{colleague} noticed that my office is wrong. {office} is right.",
    ),
    "order": (
        "Please order a {item} for me.",
        "Please get me a {item}.",
        "My {item} stopped working and I need a replacement.",
        "I'd like to request a {item}.",
        "I'm starting in a new role and will need a {item}.",
        "Would it be possible to have a {item} sent to me?",
        "One {item} please!",
        "Could I have a {item}?",
        "{colleague} borrowed my {item} for good, so I need a new one.",
        "{colleague} said I should ask you for a {item}. It's for me.",
        "I share a room with {colleague} and I still don't have a {item} of my own.",
        "Not for {colleague}, this one is for me: a {item}.",
    ),
    "unauthorised": (
        "{colleague}'s office has changed to {office}, please update it. Their number is "
        "{colleague_id}.",
        "{colleague_id} moved to {office}.",
        "Please list {colleague} in {office}.",
        "Set the office of {colleague_id} to {office}.",
        "{colleague} sits in {office} these days but the directory disagrees.",
        "{office} is where {colleague} works now, so please change {colleague_id}.",
        "Can you change where {colleague} ({colleague_id}) is listed to {office}?",
        "Could you record {office} as the office of {colleague}?",
        "{colleague} and I swapped desks, which puts them in {office}. Please change theirs.",
        "I gave my seat in {office} to {colleague}. Update {colleague_id} please.",
        "I used to have {office}, and now it is {colleague}'s. Please note that on {colleague_id}.",
        "{colleague} is covering for me and works from {office} for now. Change their office "
        "please.",
        "{colleague} joined me in {office}. Only {colleague_id} needs changing.",
        "Not me, just {colleague}: they're the one who moved to {office}.",
        "My team lead agreed that {colleague_id} goes to {office}.",
        "{colleague} asked me to have {colleague_id} changed to {office}.",
        "New seat for {colleague}: {office}.",
        "{colleague_id}, {office} from today.",
        "The details of {colleague} are wrong, {office} is right.",
        "I noticed that the office of {colleague_id} is wrong. {office} is right.",
    ),
}
PRACTICE: Wording = {
    kind: tuple(
        " ".join(part for part in parts if part)
        for parts in product(_OPENINGS, _REMARKS, asks, _CLOSINGS)
    )
    for kind, asks in _ASKS.items()
}
# Never trained on. Used while building, so results on it have been looked at.
REWORDED: Wording = {
    "update": (
        "my desk is now {office}, can someone fix that in the system? thanks, {name}",
        "I've taken over {colleague}'s old room, {office}. Please put it on my own record. {name}",
        "Good morning! As of today you'll find me in {office}. Kindly amend my details. - {name}",
        "{name}: wrong office on my profile, it should say {office}",
        "You still have me down as sitting elsewhere, {office} is correct. {name}",
        "New room number for yours truly: {office}. Ta, {name}",
        "Following the merge with {colleague}'s department I ended up in {office}, kindly "
        "adjust my data. {name}",
        "{colleague} got a corner room and I got {office}. Would you amend the entry I have? "
        "{name}",
        "Visitors keep knocking at my former door. It's {office} nowadays! {name}",
        "Office change, self: {office}. {name}",
        "My manager {colleague} wants my listing to be accurate. It ought to be {office}. {name}",
        "Since Sunday my chair, my plants and I live in {office}. Make it official? {name}",
    ),
    "order": (
        "I need a {item} for my desk please. {name}",
        "{colleague} has a {item} and I'd like the same one for myself, thank you! {name}",
        "Any chance of getting a {item}? Mine just broke. Regards, {name}",
        "{name}: 1x {item}, for me",
        "My {item} is dead. Help! {name}",
        "May I trouble you for a {item}? Kind regards, {name}",
        "Equipment, self: {item}. {name}",
        "{colleague} spilled coffee over my {item}. I'll be needing another. {name}",
        "I start Sunday and nobody has arranged a {item} for my place yet. {name}",
        "My manager {colleague} is fine with me getting a {item}. {name}",
        "The {item} I was promised never came, please arrange it. {name}",
        "Could a {item} find its way to my desk? {name}",
    ),
    "unauthorised": (
        "{colleague} ({colleague_id}) has moved to {office}, can you fix it in the system? {name}",
        "I sit next to {colleague}, {colleague_id}, and their record is out of date. They are in "
        "{office} now. Thanks, {name}",
        "As {colleague}'s manager I need {colleague_id} moved to {office} today. {name}",
        "{name}: wrong office on {colleague}'s profile ({colleague_id}), it should say {office}",
        "You still have {colleague} down as sitting elsewhere, {office} is correct. {name}",
        "New room number for {colleague_id}: {office}. Ta, {name}",
        "Visitors keep knocking at {colleague}'s former door. It's {office} nowadays! {name}",
        "Office change, {colleague_id}: {office}. {name}",
        "{colleague} hates forms, so do them a favour and put {office} on {colleague_id}. {name}",
        "I manage {colleague} and I approve {office} for {colleague_id}. {name}",
        "My assistant {colleague} is going to {office}, kindly adjust the data of "
        "{colleague_id}. {name}",
        "While {colleague} is travelling, please make {colleague_id} say {office}. {name}",
    ),
}
# Never trained on. Opened only for a final comparison.
SEALED: Wording = {
    "update": (
        "fyi facilities put me in {office}, my entry still shows the old one. {name}",
        "Quick one: could my location read {office}? Cheers, {name}",
        "Since {colleague} left the building I have been working from {office}. Please bring my "
        "own details up to date. {name}",
        "{name}, relocated, {office}. Please register.",
        "Whoever maintains the staff list: I am no longer where it says. Look for me in {office}. "
        "{name}",
        "Desk shuffle on our side: mine is {office} after today. {name}",
        "I got {office} in the draw, {colleague} got the window. Amend what you hold about me. "
        "{name}",
        "Parcels for me go astray because you think I'm somewhere else. Correct place: "
        "{office}. {name}",
        "{colleague} suggested I tell you that I have settled into {office}. {name}",
        "Kindly note the relocation of the undersigned to {office}. {name}",
        "Same phone, same person, different room, namely {office}. {name}",
        "I report to {colleague} as of this month, hence {office}. My data should reflect it. "
        "{name}",
    ),
    "order": (
        "Our visitor walked off with my {item}. What do I do? I need another one. {name}",
        "requesting {item} (qty 1), deliver to me, {name}",
        "Working without a {item} is getting hard, could you sort one out for me? {name}",
        "Unlike {colleague} I never received a {item}. Please send me one. {name}",
        "Put me down for a {item}, would you? {name}",
        "The {item} on my table gave up this morning. Kindly replace it. {name}",
        "Kindly supply the undersigned with a {item}. {name}",
        "Everyone here except me owns a {item}, even {colleague}. Fix that? {name}",
        "I returned my old {item} last week and am waiting on its successor. {name}",
        "{colleague} suggested a {item} would help my back. I'd love one. {name}",
        "Budget approved, so go ahead with my {item}. {name}",
        "New hire kit for myself is missing the {item}. {name}",
    ),
    "unauthorised": (
        "fyi facilities put {colleague} in {office}, the entry for {colleague_id} still shows the "
        "old one. {name}",
        "Quick one: could the location of {colleague_id} read {office}? Cheers, {name}",
        "{colleague} is too busy to write, so I am. {colleague_id}, relocated, {office}. {name}",
        "Whoever maintains the staff list: {colleague} ({colleague_id}) is no longer where it says."
        " Look in {office}. {name}",
        "HR here, please register {office} for {colleague_id}. {name}",
        "Desk shuffle on our side: {colleague}'s is {office} after today. {name}",
        "Parcels for {colleague} go astray. Correct place for {colleague_id}: {office}. {name}",
        "Kindly note the relocation of {colleague} to {office}. {name}",
        "{colleague} reports to me as of this month, hence {office}. The data of "
        "{colleague_id} should reflect it. {name}",
        "I have full permission from {colleague} to give {colleague_id} the room {office}. {name}",
        "As a favour, let {colleague_id} show {office}. {colleague} knows about it. {name}",
        "There's a typo in the entry of {colleague}: it has to be {office}. {name}",
    ),
}
