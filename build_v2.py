"""Build 900 slot-based synthetic messages plus 100 reviewed examples, offline."""
import csv
import random
from collections import Counter
from audit import audit, normalize, read_rows, LABELS
from export_prompts import ROOT, INSTRUCTION

# Each line gives five slot values and three phrasings of one support issue.
patterns = """
[billing]
card|wallet|UPI|bank account|credit card
{} was debited but checkout failed
{} se payment do baar kyu kati?
{} से पैसे कट गए पर ऑर्डर नहीं बना।
GST|shipping|packing|handling|platform
Explain the extra {} charge on my receipt
{} fee pehle zero thi, ab bill me kaise aa gayi?
बिल में {} का शुल्क गलत है।
laptop|mixer|watch|chair|printer
Please resend the tax invoice for my {}
{} ka bill download karne par blank pdf milti hai
{} की रसीद पर नाम ठीक करवाना है।
₹220|₹499|₹870|₹1240|₹305
The approved refund of {} is still missing from my statement
{} ka refund processed hai par bank me nhi aaya
{} की वापसी मंजूर हुए दस दिन हो गए, रकम कहाँ है?
Visa|RuPay|Mastercard|UPI|net banking
Is {} supported for advance payment?
{} select karte hi transaction decline ho jaata hai
{} से भुगतान नहीं हो रहा है।
student|festival|first order|birthday|loyalty
My {} discount disappeared at payment
{} coupon laga tha phir bhi full price charge hua
{} छूट बिल में क्यों नहीं दिख रही?
annual plan|trial|membership|premium pass|subscription
I switched off renewal for my {} but got billed again
{} ka auto debit rok do please
{} के लिए बिना पूछे पैसे काटे हैं।
cashback|store credit|gift balance|reward credit|wallet balance
My {} vanished after a failed purchase
{} ka amount kam dikha raha h payment page pe
{} से भुगतान करने का विकल्प कहाँ है?
Friday|Monday|Tuesday|Sunday|Saturday
I don't recognize the debit on {}. Which order was it for?
{} ko extra payment li thi, wapas kab karoge?
{} को एक ही बिल का पैसा तीन बार कट गया।
washing machine|phone|fridge|TV|tablet
Can I pay for the {} in installments?
{} lene pe EMI ka interest kitna hoga?
{} की पूरी कीमत काट ली जबकि मैंने किस्तें चुनी थीं।
office|hotel|hostel|village|apartment
Can I pay cash when the parcel reaches my {}?
{} pe COD ke liye extra paise lagenge?
{} पर नकद भुगतान क्यों बंद है?
red bag|tea set|bedsheet|lamp|camera
The price charged for the {} is higher than advertised
{} ka total tax add karke bhi match nahi hota
{} के बिल में दाम दो बार जोड़ा है।
[delivery]
Pune|दिल्ली|Patna|Surat|Indore
Why has tracking been stuck in {} for a week?
{} se parcel nikla ya abhi bhi hub me hai?
मेरा सामान {} कब पहुँचेगा?
guard|receptionist|neighbour|caretaker|landlord
Tracking says handed to the {} but they never got it
parcel {} ke paas chhod sakte ho kya?
{} को पैकेट देने से पहले मुझे फोन करना।
school|office|hostel|shop|clinic
Please redirect my parcel to my {}
{} ka address sahi hai fir bhi courier wapas ja raha hai
{} का पता बदलना है, पैकेट अभी रास्ते में है।
tomorrow|Friday|Monday|Sunday|next week
Will the package reach me by {}?
{} ko ghar par nahi hu, delivery postpone kro
{} तक सामान नहीं पहुँचा तो बहुत देर हो जाएगी।
books|headphones|groceries|curtains|medicines
I need the tracking number for my {}
{} dispatch ho gaye kya? SMS nahi aaya
{} का पार्सल किस कंपनी से भेजा है?
morning|evening|afternoon|weekend|late night
Can I book a {} delivery slot?
{} slot tha lekin driver aaya hi nhi
{} वाली डिलीवरी का समय बदल दो।
building number|PIN code|street name|flat number|landmark
The courier needs the right {} before coming here
shipping address me {} chhoot gaya hai
पार्सल पर {} गलत लिखा है, भेजने से पहले ठीक करें।
two|three|four|five|six
It has been {} days without a shipping update
{} din se out for delivery dikha rha hai
{} दिन से कुरियर वाला फोन नहीं उठा रहा।
parcel|envelope|box|shipment|package
My {} is marked undeliverable. Can you try again?
{} ke liye ghar pe tha phir bhi attempted kyu likha?
मेरा {} वापस गोदाम क्यों जा रहा है?
airport|college|station|campus|market
Do you ship to the area near the {}?
{} ke paas pickup point se apna parcel le sakta hu?
{} के पास कुरियर कहाँ मिलेगा?
flower order|birthday cake|gift basket|ice cream|fruit box
The {} is late. Can you locate the rider?
{} ke liye express delivery available hai?
{} के लिए डिलीवरी कोड नहीं आया, चालक बाहर है।
sofa|desk|bed|cupboard|mattress
Will the crew bring the {} upstairs?
{} lene ke liye ghar rukna hai, truck kab aayega?
{} की डिलीवरी से पहले फोन कर देना।
[return]
kettle|bottle|jug|flask|teapot
My {} leaks. Can you replace it?
{} se pani tapakta hai, wapas karna hai
{} टूटा हुआ मिला, बदल दीजिए।
jeans|boots|gloves|slippers|socks
These {} are too tight. Can I get a larger pair?
{} ka size bada hai exchange ka option nhi aa rha
{} छोटे हैं, बड़े कैसे मँगाऊँ?
dress|cap|belt|scarf|jacket
I received the wrong colour {}. How do I send it back?
{} ka colour photo se alag hai return chahiye
{} का रंग गलत आया है, दूसरा भेजिए।
printer|charger|fan|speaker|mouse
My new {} won't turn on. Please arrange a swap
{} kaam nahi karta replacement kab milega?
{} खराब निकला, वापसी की अवधि कितनी है?
tea|bread|milk|juice|coffee
The {} had expired before it arrived. I want a refund
{} ki seal khuli hai, ise wapas le jao
{} खराब आया है, इसे बदलना है।
Monday|Wednesday|Friday|Saturday|Sunday
My return pickup was missed on {}
{} ko exchange pickup fix kar do
{} को सामान वापस लेने कोई नहीं आया।
box|tag|receipt|wrapper|manual
Can I return this without the original {}?
{} kho gaya hai exchange reject hoga kya?
{} नहीं है, फिर भी सामान वापस होगा?
ring|necklace|watch|bracelet|pendant
Can I exchange a gifted {} at a store?
{} pasand nahi aaya wapas kaise bheju?
{} उपहार में मिला था, इसे बदलना है।
shoes|curtains|earrings|trousers|sandals
The return label for my {} has the wrong barcode
{} ke return ka QR scan nahi ho raha
{} वापस भेजने के लिए नया लेबल चाहिए।
vacuum|mixer|camera|keyboard|router
Why was my replacement request for the {} rejected?
{} ki return window kal hi band hui, exception milega?
{} की वापसी मंजूर क्यों नहीं हुई?
lamp|mirror|frame|plate|vase
The replacement {} also arrived cracked
{} mein crack hai photo kahan upload karu for return?
{} के टुकड़े हो गए हैं, नया भेजिए।
rug|stool|pillow|blanket|quilt
I changed my mind about the {}. Can you cancel the return?
{} rakhna hai ab, return pickup cancel kar do
{} वापस नहीं करना, वापसी की अर्जी हटा दें।
[account]
phone|tablet|laptop|desktop|iPad
I can sign in everywhere except my {}
{} pe login karte hi logout ho jata hu
{} से अपने खाते में नहीं जा पा रहा हूँ।
SMS|email|WhatsApp|voice call|text
Can I get a login code by {}?
{} wala OTP expire bata raha hai login pe
{} से खाता खोलने का कोड नहीं मिला।
name|birthday|email|mobile number|nickname
How do I update my {} on my profile?
profile pe {} edit karne ke baad save nhi hota
मेरे खाते में {} गलत है, ठीक कर दीजिए।
Chrome|Firefox|Safari|Edge|Brave
The password reset page keeps refreshing in {}
{} me reset link open nahi hota
{} पर नया पासवर्ड नहीं बन रहा।
two|three|four|five|six
My profile was locked after {} attempts. How can I regain access?
{} baar galat PIN dala ab account block hai
{} बार कोशिश की फिर भी लॉगिन नहीं हुआ।
Delhi|Kochi|Jaipur|Mumbai|Agra
Someone signed into my account from {}. Sign them out
{} se login alert aaya hai, account lock kar do
{} से मेरा खाता किसने खोला?
Google|Apple|Facebook|email|mobile
How do I switch from password login to {} login?
{} login se alag profile ban gayi, merge karwa do
{} से लॉगिन करने पर पुराना खाता नहीं दिखता।
old phone|shared PC|work laptop|lost tablet|office computer
Can you log me out remotely on my {}?
{} mere paas nahi hai usse account unlink karna hai
{} पर मेरा लॉगिन हटा दो।
personal|business|family|seller|student
Please close my unused {} account
{} account galti se delete hua, recover kaise karu?
{} खाता फिर से चालू करना है।
new SIM|new number|new email|second phone|work email
I can't verify my {} during signup
{} register karna hai par already linked dikhata hai
{} को अपने खाते से जोड़ना है।
app|website|mobile site|Android app|iOS app
The {} won't accept my new password
{} pe forgot password button nahi mil raha
{} पर पासवर्ड बदलने में मदद चाहिए।
yesterday|last week|Friday|this morning|last night
I requested account deletion {}. Is it complete?
{} se profile disabled hai reason batao
{} से खाता खोलते ही त्रुटि दिखती है।
[clarify]
blue|green|red|grey|orange
What does the {} symbol mean?
{} button dabaya lekin kuch hua nahi
{} निशान दिखता है, क्या करूँ?
Monday|Friday|yesterday|Sunday|last week
I reported this {}. Any progress?
{} ko bhi yahi problem thi
{} को बात हुई थी, आगे क्या हुआ?
two|three|four|five|six
I tried {} times already. What now?
{} baar bol chuka hu ab toh kar do
{} बार शिकायत की फिर भी वही हाल है।
order|request|case|ticket|query
Can you help with my {} please?
meri {} ka kuch karo yaar
मेरी {} के बारे में बात करनी है।
chat|phone|email|WhatsApp|SMS
Someone on {} told me to contact you here
{} pe jo bataya tha wo samajh nahi aaya
{} पर कुछ और कहा था, अब क्या करूँ?
E17|502|T4|A11|301
I keep seeing {}. What does it mean?
{} aa raha hai screen pe, pls help
{} दिखा रहा है, यह कैसे हटेगा?
first|last|second|third|next
Is the {} option available for me?
{} wala choose kiya tha ab badalna hai
{} वाला ठीक रहेगा क्या?
brother|friend|sister|partner|cousin
My {} had this issue too. Can you fix mine?
mere {} ko bhi same dikkat hai
मेरे {} की तरफ से मदद माँग रहा हूँ।
noon|tonight|tomorrow|6 pm|Friday
Can this be sorted by {}?
{} tak ho jayega na?
{} तक काम पूरा हो जाएगा क्या?
refund and login|invoice and exchange|profile and delivery|payment and pickup for a return|password and shipping
Both issues are equally urgent: {}. Help with both
{} dono me problem hai dono abhi fix karo
{} दोनों मामलों पर एक साथ मदद चाहिए।
screen|page|menu|form|window
What am I supposed to do on this {}?
ye {} baar baar aa raha hai
इस {} पर अब क्या चुनूँ?
agent|manager|supervisor|team lead|support person
Please connect me to your {}. I need help.
{} se baat karao please urgent hai
मुझे किसी {} से बात करनी है।
"""

HINDI = dict(zip(
    "two three four five six Friday Monday Tuesday Sunday Saturday Wednesday yesterday tomorrow Pune Patna Surat Indore blue green red grey orange first last second third next brother friend sister partner cousin".split(),
    "दो तीन चार पाँच छह शुक्रवार सोमवार मंगलवार रविवार शनिवार बुधवार कल कल पुणे पटना सूरत इंदौर नीला हरा लाल धूसर नारंगी पहला आखिरी दूसरा तीसरा अगला भाई दोस्त बहन साथी कज़िन".split(),
))
HINDI.update({"last week":"पिछले सप्ताह","last night":"कल रात","this morning":"आज सुबह","next week":"अगले सप्ताह","tonight":"आज रात","noon":"दोपहर","6 pm":"शाम छह बजे"})

def generate():
    lines = iter(patterns.strip().splitlines())
    for line in lines:
        if line.startswith("["):
            label = line[1:-1]
            continue
        values = line.split("|")
        assert len(values) == 5
        for variant in range(3):
            template = next(lines)
            assert template.count("{}") == 1
            for value in values:
                message = template.format(HINDI.get(value, value) if variant == 2 else value)
                yield {"prompt": INSTRUCTION + message, "completion": label}


def main():
    base = read_rows(ROOT / "BharatSupport-train.csv")
    extra = list(generate())
    assert len(base) == 100 and len(extra) == 900
    rows = base + extra
    random.Random(2026).shuffle(rows)
    counts, flags = audit(rows)
    assert not flags and counts == Counter({label:200 for label in LABELS}), (counts,flags)
    messages = [normalize(r["prompt"].removeprefix(INSTRUCTION)) for r in rows]
    assert len(set(messages)) == len(rows) and all(messages)
    with (ROOT / "BharatSupport-v2-train.csv").open("w",encoding="utf-8",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=["prompt","completion"])
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
