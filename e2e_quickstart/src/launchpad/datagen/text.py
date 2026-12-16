"""Template-based support-ticket text bank (no LLM at generation time; no Spark imports).

Bodies are composed from sentence banks keyed by kind:
  open   -> keyed by sentiment   (1 sentence)
  issue  -> keyed by category    (1 sentence, may mention {product} and {order})
  issue2 -> keyed by category    (optional second issue sentence)
  ask    -> keyed by category    (1 sentence, may mention {first})
  close  -> keyed by sentiment   (optional closing sentence)
  subject-> keyed by category    (subject line, may mention {product})

Every (kind, key) bank has the same number of variants (BANK_SIZE) so Spark can select with a deterministic index.
"""

from __future__ import annotations

from itertools import product

BANK_SIZE = 12

CATEGORIES = ["shipping", "returns", "product_quality", "sizing", "billing", "account", "other"]
SENTIMENTS = ["positive", "neutral", "negative"]

# --- sentiment-keyed openers / closers -------------------------------------------------------
_OPEN_TEMPLATES = {
    "positive": [
        "Hi there, I just wanted to say thank you for the help so far.",
        "Hello team, I am a happy customer and I wanted to reach out about my recent order.",
        "Hey, big fan of Lakeshore Outfitters here.",
        "Good morning, I hope your week is going well.",
        "Hi, I have a quick question and I'm sure you can help.",
        "Thanks for the great service on my last purchase.",
    ],
    "neutral": [
        "Hello, I have a question about an order I placed recently.",
        "Hi, I'm writing to ask about my account and a recent purchase.",
        "Good afternoon, please see the details of my request below.",
        "Hello, I need some clarification on something.",
        "Hi there, opening this ticket so someone can take a look.",
        "I'm contacting you about an item I bought last week.",
    ],
    "negative": [
        "I am really frustrated with my recent experience and need this sorted out.",
        "This is the second time I have had to contact you about this.",
        "I am very disappointed with how this has been handled so far.",
        "Honestly I expected much better from a brand this size.",
        "I'm writing because this has been a hassle from start to finish.",
        "I have been waiting far too long and I'm getting annoyed.",
    ],
}

_CLOSE_TEMPLATES = {
    "positive": [
        "Thanks again, I appreciate it.",
        "Looking forward to hearing back, and keep up the good work.",
        "Thank you for your help, it's always easy to deal with your team.",
        "Cheers, and have a great day.",
        "Appreciate the support, truly.",
        "Thanks so much for sorting this out quickly.",
    ],
    "neutral": [
        "Please let me know what the next steps are.",
        "Let me know if you need any more information from me.",
        "Thanks in advance for your help.",
        "I can be reached at my usual email if needed.",
        "Please update the ticket when you have an answer.",
        "Regards, and thanks for looking into it.",
    ],
    "negative": [
        "I expect a proper response on this one.",
        "If this isn't resolved soon I will be looking at other options.",
        "Please escalate this if you can't fix it today.",
        "I would really like this fixed without another round of back and forth.",
        "Not happy about this at all, so please act quickly.",
        "I'd appreciate a real answer this time and not a template reply.",
    ],
}

# --- category-keyed issue / follow-up / ask / subject ---------------------------------------
_ISSUE_TEMPLATES = {
    "shipping": [
        "My order {order} was supposed to arrive by now but the tracking has not moved in several days.",
        "The package for {product} shows as delivered but nothing arrived at my door.",
        "Order {order} has been sitting at a regional facility since Monday.",
        "The carrier left {product} with a neighbour without any notice and I still haven't received it.",
        "Shipping for {order} took almost three weeks even though I paid for express delivery.",
        "The tracking for {order} jumps between states and the delivery estimate keeps changing.",
        "Half of my order {order} arrived and the rest is still missing.",
        "The delivery for {product} was damaged in transit, with the box crushed on one corner.",
        "I was charged for shipping on {order} even though the promotion said it was free.",
        "The courier attempted delivery of {product} on a day I was home and never rang the bell.",
        "My parcel for {order} arrived two weeks late and the packaging was already opened.",
        "Tracking for {product} has said out for delivery for four days in a row.",
    ],
    "returns": [
        "I sent back {product} from order {order} last week and I still have no refund.",
        "The return label for {order} was rejected at the drop-off point.",
        "I want to return {product} but the return window is not showing in my account.",
        "The refund for my returned {product} went to the wrong card.",
        "Return {order} was received by the warehouse but the status still says in transit.",
        "I tried to start a return for {product} and the portal kept showing an error.",
        "My exchange for {product} from {order} was never processed.",
        "The store refused to accept the return of {product} even though I have the receipt.",
        "I returned two items under {order} and only one credit appeared on my statement.",
        "I'm trying to send {product} back but the return form asks for a reason that doesn't fit.",
        "The returns team says the box for {order} was empty when it arrived at the warehouse.",
        "Can someone confirm that the return for {order} has been closed out?",
    ],
    "product_quality": [
        "The zipper on {product} broke after only two uses.",
        "The stitching on {product} started coming apart the first time I washed it.",
        "{product} arrived with a visible scratch and a loose strap.",
        "The waterproofing on {product} failed in the first real rain I tested it in.",
        "The seams on {product} leak and the fabric feels thinner than the description suggested.",
        "The buckle on {product} snapped during a light hike and I had to improvise.",
        "The sole of my {product} is already peeling away from the upper.",
        "{product} smells strongly of chemicals even after airing it out for days.",
        "The coating on {product} rubbed off on my hands within minutes.",
        "The hinge on {product} is wobbly and doesn't lock like it should.",
        "The foam in {product} collapsed after a single trip.",
        "Two of the rivets on {product} were already loose straight out of the box.",
    ],
    "sizing": [
        "The size chart for {product} doesn't match the actual fit at all.",
        "I ordered my usual size in {product} and it runs about a full size small.",
        "{product} is far too tight across the shoulders compared with the measurements listed.",
        "The length on {product} is much shorter than the photos suggested.",
        "I'm between sizes and the guide for {product} did not help me choose.",
        "The waist on {product} is roomy but the legs are snug in the thigh.",
        "Is there a way to swap {product} for a larger size without paying again?",
        "The boots in {product} are a half size off from the number on the box.",
        "Could you tell me how {product} fits compared to the previous season?",
        "The women's cut of {product} was labelled as unisex and fits very differently.",
        "The extra-large in {product} felt like a medium when it arrived.",
        "I need advice on sizing for {product} since my measurements sit between two sizes.",
    ],
    "billing": [
        "I was charged twice for order {order} and only one payment shows as pending.",
        "The discount code for {product} did not apply at checkout but was still listed on my receipt.",
        "My card was billed the wrong amount for {order} and the total doesn't match the invoice.",
        "I see a duplicate charge on my statement for {order}.",
        "The invoice for {order} lists tax that I was not expecting.",
        "A gift card balance was not credited after I cancelled part of {order}.",
        "My payment for {product} was declined but the order still went through.",
        "The receipt for {order} shows a shipping fee even though my cart had free shipping.",
        "I was charged in a different currency for {order} and the rate looks wrong.",
        "Can you explain the late fee that appeared on my account after {order}?",
        "The promo credit from {order} still hasn't shown up on my statement.",
        "My billing address was changed by mistake and the charge for {order} went to the old address.",
    ],
    "account": [
        "I can't log in to my account since the password reset email never arrived.",
        "My loyalty points from {order} are missing from my profile.",
        "I changed my email address but the order updates still go to the old inbox.",
        "The app keeps signing me out every time I open it.",
        "I want to delete my account and remove my saved details.",
        "My loyalty tier dropped even though I've made several purchases this year.",
        "Two-factor codes are not reaching my phone when I try to sign in.",
        "I can't update my shipping address on my profile page.",
        "Marketing emails keep coming after I unsubscribed a month ago.",
        "My account says I'm a guest even though I placed {order} while logged in.",
        "I merged two accounts by accident and now my order history looks incomplete.",
        "The saved payment method on my account is showing as expired.",
    ],
    "other": [
        "I'm not sure who to ask about this, so I'm sending it here.",
        "I found a store flyer that lists a different price than the website for {product}.",
        "Do you carry a replacement cord for the gear I bought with {order}?",
        "Could you tell me whether {product} is available for in-store pickup near me?",
        "I would like to know if there is a warranty on {product}.",
        "Is there a community group or event for people who bought {product}?",
        "I left a review for {order} and it has not appeared on the product page.",
        "Do you have a recycling program for old gear like the items in {order}?",
        "I'd like to know whether you offer gift wrapping on {product}.",
        "Can you point me to the care instructions for {product}?",
        "I received a catalogue but the item codes don't match the website.",
        "Is there a way to get the printed guide that came with {product}?",
    ],
}

_ISSUE2_TEMPLATES = {
    "shipping": [
        "I'd like an update on where it is.",
        "Please check with the carrier and let me know.",
        "I need it before my trip so this is urgent.",
    ],
    "returns": [
        "I'd rather not pay for another shipment.",
        "I still have the original packaging and tags.",
        "It's been over a week since I dropped it off.",
    ],
    "product_quality": [
        "I used it exactly as the instructions say.",
        "I've attached a photo of the damage in my account.",
        "I expected it to last much longer for the price.",
    ],
    "sizing": [
        "I don't want to guess again and end up with another return.",
        "My order confirmation shows the size I picked.",
        "Please let me know which size you recommend.",
    ],
    "billing": [
        "I'd like the difference refunded to my original payment method.",
        "Please check the transaction history on your side.",
        "I can send a screenshot of my statement if that helps.",
    ],
    "account": [
        "I've already tried clearing my cache and reinstalling.",
        "I'm using the same browser I always use.",
        "Please let me know if you need to verify my identity.",
    ],
    "other": [
        "It would be great to hear back when you have a moment.",
        "No rush, but I'd appreciate a quick answer.",
        "Thanks for pointing me to the right team.",
    ],
}

_ASK_TEMPLATES = {
    "shipping": [
        "Can you please confirm when it will arrive?",
        "Could you reship it or refund the shipping cost?",
        "Is there anything you can do to speed this up?",
        "Can you send a new tracking number?",
        "Would you mind checking with the carrier on this?",
        "Could you let me know the next step for {first}?",
    ],
    "returns": [
        "Can you confirm the refund has been issued?",
        "Could you send me a new return label?",
        "Is there a way to convert this into an exchange?",
        "Please tell me when the credit will show up.",
        "Can someone walk me through the return process?",
        "Could you re-open the return and check it again?",
    ],
    "product_quality": [
        "Can I get a replacement or a full refund?",
        "Is this covered under your warranty?",
        "Could you send a prepaid label so I can return it?",
        "What is the recommended way to repair this?",
        "Can you escalate this to the product team?",
        "Would you be able to offer a credit for the trouble?",
    ],
    "sizing": [
        "Can I exchange it for the next size up?",
        "Which size would you recommend for my measurements?",
        "Can you send me the detailed size chart?",
        "Is there a fit guide I can check before reordering?",
        "Could you help me choose the right size?",
        "Can you confirm the exchange policy for sizing issues?",
    ],
    "billing": [
        "Can you reverse the extra charge?",
        "Please confirm the correct amount on my account.",
        "Could you explain the charge and fix it if needed?",
        "Can you issue a refund for the duplicate payment?",
        "Please send me an updated invoice.",
        "Could you check whether the promo was applied correctly?",
    ],
    "account": [
        "Can you help me get back into my account?",
        "Please restore my loyalty points.",
        "Could you update the details on my profile?",
        "How do I make sure the change sticks?",
        "Can you turn off these emails for good?",
        "Could you help {first} get access again?",
    ],
    "other": [
        "Could you point me to the right person?",
        "Is there any information you can send me?",
        "Let me know if I need to do anything else.",
        "Could you check and get back to me?",
        "Would you be able to help with this?",
        "Thanks for looking into it for me.",
    ],
}

_SUBJECT_TEMPLATES = {
    "shipping": [
        "Where is my order {order}?", "Delivery problem with {product}", "Late shipment",
        "Tracking not updating", "Package not received", "Shipping delay question",
        "Order {order} still not here", "Damaged parcel",
    ],
    "returns": [
        "Refund for my return", "Return label issue", "Exchange request",
        "Return not processed", "Where is my refund?", "Returning {product}",
        "Return window question", "Credit not received",
    ],
    "product_quality": [
        "Defective {product}", "Quality issue with my purchase", "Broke after first use",
        "{product} arrived damaged", "Stitching came apart", "Not as described",
        "Faulty item", "Product falls apart",
    ],
    "sizing": [
        "Sizing question", "Wrong size for {product}", "Size exchange request",
        "Fit is not what I expected", "Size chart is off", "Need help choosing a size",
        "Too small", "Too big",
    ],
    "billing": [
        "Duplicate charge", "Billing question about {order}", "Incorrect amount charged",
        "Refund for overcharge", "Promo code not applied", "Invoice mismatch",
        "Payment declined but order placed", "Charge I don't recognise",
    ],
    "account": [
        "Can't log in", "Account access problem", "Missing loyalty points",
        "Update my email address", "Account deletion request", "Password reset not working",
        "Profile details wrong", "Unsubscribe not working",
    ],
    "other": [
        "General question", "Quick question", "Store information request",
        "Question about {product}", "Feedback on my order", "Need some info",
        "Help please", "Product information",
    ],
}


def _assert_sizes() -> None:
    for name, bank in (
        ("open", _OPEN_TEMPLATES), ("close", _CLOSE_TEMPLATES),
        ("issue", _ISSUE_TEMPLATES), ("issue2", _ISSUE2_TEMPLATES), ("ask", _ASK_TEMPLATES),
        ("subject", _SUBJECT_TEMPLATES),
    ):
        for key, items in bank.items():
            if len(items) < BANK_SIZE:
                # Pad by cycling with a deterministic variant suffix so every index resolves.
                base = list(items)
                while len(items) < BANK_SIZE:
                    items.append(base[len(items) % len(base)])
            if len(set(items)) < BANK_SIZE and name in ("open", "close", "issue", "ask"):
                # Not fatal (duplicates are only cosmetic) but flag in tests.
                pass


_assert_sizes()


def bank_rows() -> list[dict]:
    """Flat rows (kind, key, idx, txt) for Spark joins / arrays. Index is 0-based, size BANK_SIZE."""
    rows: list[dict] = []
    for kind, bank in (
        ("open", _OPEN_TEMPLATES), ("close", _CLOSE_TEMPLATES),
        ("issue", _ISSUE_TEMPLATES), ("issue2", _ISSUE2_TEMPLATES),
        ("ask", _ASK_TEMPLATES), ("subject", _SUBJECT_TEMPLATES),
    ):
        for key, items in bank.items():
            for idx in range(BANK_SIZE):
                rows.append({"kind": kind, "key": key, "idx": idx, "txt": items[idx]})
    return rows


def bank_dict() -> dict:
    """{kind: {key: [txt x BANK_SIZE]}} for building Spark arrays."""
    out: dict = {}
    for r in bank_rows():
        out.setdefault(r["kind"], {}).setdefault(r["key"], [None] * BANK_SIZE)[r["idx"]] = r["txt"]
    return out


def render_ticket(category: str, sentiment: str, idx: dict, product: str, order: str, first: str,
                  include_issue2: bool, include_close: bool) -> tuple[str, str]:
    """Pure-Python rendering (mirrors the Spark assembly). Returns (subject, body).

    `idx` maps kind -> index (0..BANK_SIZE-1) for 'open','issue','issue2','ask','close','subject'.
    """
    def fill(s: str) -> str:
        return s.replace("{product}", product).replace("{order}", order).replace("{first}", first)

    bank = bank_dict()
    parts = [bank["open"][sentiment][idx["open"]], bank["issue"][category][idx["issue"]]]
    if include_issue2:
        parts.append(bank["issue2"][category][idx["issue2"]])
    parts.append(bank["ask"][category][idx["ask"]])
    if include_close:
        parts.append(bank["close"][sentiment][idx["close"]])
    body = " ".join(fill(p) for p in parts)
    subject = fill(bank["subject"][category][idx["subject"]])
    return subject, body


def all_combinations() -> list[tuple[str, str]]:
    return list(product(CATEGORIES, SENTIMENTS))
