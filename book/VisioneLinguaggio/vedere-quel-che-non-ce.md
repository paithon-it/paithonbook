---
titolo_ricerca: "Allucinazione visiva nei modelli multimodali"
descrizione: "Perché un modello che vede descrive oggetti assenti dall'immagine,
  come si misura il difetto con una domanda a due risposte e da dove nasce."
---
# Allucinazione visiva: la forchetta che non c’era

Apparecchia metà di un tavolo con un piatto, un coltello alla sua destra e un
bicchiere. Poi fotografa il tavolo e chiedi a un modello che vede e parla che
cosa c'è sopra. È probabile che nella risposta compaia anche una forchetta,
magari «a sinistra del piatto», nominata con la stessa sicurezza del bicchiere,
eppure sul tavolo una forchetta non c'è mai stata.

Viene spontaneo considerarlo un errore di percezione, come una macchia sul
sensore o un riflesso scambiato per un oggetto, e cercare il rimedio nella
vista. Di solito, però, il modello non ha visto male: ha *scritto bene*. Nelle
didascalie delle fotografie, accanto a un piatto e a un coltello compare spesso
una forchetta, e un modello addestrato a continuare le frasi in modo plausibile
la scrive, perché nei testi da cui ha imparato la frase senza forchetta è meno
probabile.

Ancora prima di guardare la fotografia, il modello si aspetta una certa
continuazione del testo. Questa aspettativa si chiama **priore linguistico**
(*language prior*): è la distribuzione di probabilità sulla parola successiva,
calcolata tenendo conto soltanto del testo già scritto. In formula è
$p_\theta(y_t \mid y_{<t})$, cioè la probabilità del token al passo corrente,
dati i token che lo precedono. Il nome «priore» indica che questa distribuzione
viene prima dell'immagine e non dipende da essa. Ci chiediamo allora perché il
priore prevalga così spesso sull'immagine, come se ne misuri la forza e che
cosa possa contenerlo.

## Un errore che non nasce solo negli occhi

L’{doc}`apertura del capitolo </VisioneLinguaggio/overview>` ha già dato un
nome al fenomeno, allucinazione visiva, e ne ha indicato la causa principale:
la funzione di perdita che l'addestramento rende minima premia il modello che
indovina le parole, e un modello che le indovina bene impara a fare a meno di
guardare. Formulato con precisione, il ragionamento mostra anche in quali
punti si può intervenire.

`````{tab} Elementare

Quando scrivi «a domani e buona», la tastiera del telefono ti propone «serata».
Non sa che cosa stai per dire, ma sa come finiscono di solito le frasi, e
sbaglia così di rado che non ce ne accorgiamo più.

Un modello che descrive una fotografia fa lo stesso lavoro, con una differenza:
fra gli indizi su cui si basa c'è anche l'immagine. L'immagine, però, è
soltanto un indizio fra gli altri, e non ha l'ultima parola. Se è sfocata, se
l'angolo del tavolo resta fuori dall'inquadratura, o se su quel tavolo una
forchetta starebbe benissimo, l'indizio debole perde e vince l'abitudine, che
chi studia questi modelli chiama priore linguistico.

Un esempio con dei numeri inventati mostra quanto convenga l'abitudine.
Supponiamo che, su cento fotografie in cui compare un coltello, in ottanta ci
sia anche una forchetta. Un modello che non guarda affatto e risponde sempre
«sì, c'è la forchetta» indovina ottanta volte su cento. Per superare l'ottanta
per cento bisogna guardare l'immagine, ma [l'addestramento spinge
poco in questa direzione, perché premia la risposta giusta in media, e gran
parte delle risposte giuste si ottiene anche a occhi chiusi]{.pt-matita}.
Guardare non è vietato, ma resta facoltativo.

L'abitudine, poi, parte in vantaggio. La tastiera lavora con le frasi da anni,
mentre la telecamera le è stata collegata ieri, e il filo che le unisce è
nuovo. All'inizio, quindi, è probabile che ignorare la foto peggiori di poco le
risposte.

C'è infine il materiale da cui il modello ha imparato: molte delle descrizioni
di fotografie che ha studiato sono state scritte da un altro programma.
Quel programma aveva davanti due righe di didascalia e non la foto, e dove
leggeva «tavola apparecchiata» ha aggiunto piatto, coltello e forchetta. Quella
forchetta stava nei dati prima ancora che qualcuno facesse una
domanda.

`````

`````{tab} Superiore

Consideriamo un modello con connettore {cite}`liu2023visual`. Il suo
addestramento minimizza la cross-entropia autoregressiva
$\mathcal{L}(\theta) = -\sum_t \log p_\theta\big(y_t \mid
y_{<t}, E(\mathbf{I})\big)$, dove $y_t$ è il token al passo $t$, $\mathbf{I}$
l'immagine ed $E$ l'encoder visivo con il suo connettore. La log-probabilità di
ciascun token si scompone come segue:

$$
\log p_\theta\big(y_t \mid y_{<t}, E(\mathbf{I})\big) =
\underbrace{\log p_\theta\big(y_t \mid y_{<t}\big)}_{\text{priore linguistico}} +
\underbrace{\log \frac{p_\theta\big(y_t \mid y_{<t}, E(\mathbf{I})\big)}{p_\theta\big(y_t \mid y_{<t}\big)}}_{\text{contributo visivo}},
$$

dove il primo addendo è la log-probabilità che il modello assegna al token
senza vedere l'immagine. Si noti che l'identità è algebrica e vale sempre,
mentre le etichette attribuite ai due addendi richiedono un'ipotesi aggiuntiva.
La rete interrogata senza immagine, infatti, non calcola il marginale vero
$\mathbb{E}_{\mathbf{I}}\big[p_\theta(y_t \mid y_{<t},
E(\mathbf{I}))\big]$: segue un percorso di calcolo diverso, che non è mai stato
addestrato a marginalizzare.

Nella misura in cui la rete approssima quel marginale, il primo addendo stima il
priore linguistico e il secondo la **mutua informazione puntuale** (*pointwise
mutual information*) fra il token e l'immagine, dato il prefisso. Per
predittori ottimi, la riduzione della perdita che si ottiene condizionando
sull'immagine coincide con la mutua informazione condizionata
$\mathcal{I}(Y_t; E(\mathbf{I}) \mid Y_{<t})$, dove le maiuscole indicano i
token considerati come variabili aleatorie. Ne segue che, [dove la didascalia è
già prevedibile dal solo testo, questa quantità è piccola]{.pt-matita}, e con
essa è piccolo il gradiente che spinge il percorso visivo a diventare utile.

Il punto di partenza dell'ottimizzazione può aggravare questo squilibrio. Il
priore arriva già formato da un pre-addestramento testuale molto più lungo,
mentre il connettore parte da pesi casuali e conta decine o centinaia di
milioni di parametri (ad esempio 21 milioni nel proiettore di LLaVA-1.5, 188
nel Q-Former di BLIP-2), contro i miliardi del modello di linguaggio. Una
spiegazione plausibile, da verificare caso per caso, è che al termine del
pre-addestramento testuale la perdita sia già bassa senza l'immagine, e che il
gradiente diretto al percorso visivo sia quindi debole fin dall'inizio. Finché
il connettore ha pesi casuali, l'immagine entra nel modello come rumore: per
questo la prima fase dell'addestramento aggiorna soltanto il connettore.

Un ultimo contributo nasce nei dati stessi. I corpora di istruzione visiva
generati da un modello di solo testo a partire da didascalie e riquadri (la
procedura discussa in {doc}`Innestare gli occhi
</VisioneLinguaggio/innestare-gli-occhi>`) contengono affermazioni che il
modello generatore non poteva verificare. Secondo l'analisi automatica di
HalluciDoctor, nei 158 000 esempi del primo LLaVA il 28% delle frasi nomina un
oggetto che nell'immagine non c'è {cite}`yu2024hallucidoctor`.

`````

La causa è la stessa delle allucinazioni testuali, le «risposte fluenti ma
sbagliate» che la {doc}`sezione sulle famiglie di modelli
</Transformers/multimodalita>` ha già ricondotto all'obiettivo con cui il
modello è addestrato. La sezione {doc}`LLMOps </MLOps/llmops>` le metterà poi
fra le cose da sorvegliare in un modello in servizio. Rispetto al caso testuale,
però, ci sono un'aggravante e un'attenuante. L'aggravante è che qui una fonte di
verità c'era, allegata alla richiesta, e il modello l'ha ignorata. L'attenuante,
se così si può chiamare, è che proprio quella fonte permette di misurare il
fenomeno: per verificare la risposta a una domanda di storia bisogna
consultare i libri, mentre per una fotografia la risposta giusta sta nella
fotografia stessa.

## Valutare una descrizione in testo libero

Misurare il fenomeno, però, è più difficile di quanto sembri. Se chiedi a un
modello «descrivi questa immagine», ottieni sei righe di testo da valutare, e
bisogna capire quale parola è sbagliata. Se il testo dice, ad esempio, «un
tavolo apparecchiato con piatto, coltello e forchetta, pronto per il pranzo»,
l'errore è una parola su dodici, ma per accorgersene bisogna prima stabilire
quali parole sono affermazioni sul mondo, e poi verificarle una per una.

Il metodo classico risale al 2018 e si chiama **CHAIR**
{cite}`rohrbach2018object`, dalle iniziali di *Caption Hallucination Assessment
with Image Relevance*: misura quanti oggetti inventati contengono le didascalie
generate, rispetto a ciò che l'immagine contiene. Si fissa un elenco chiuso di
categorie di oggetti e si cercano i loro nomi nel testo generato, aiutandosi
con una tabella di sinonimi e di plurali.

Si calcolano poi due rapporti. Il primo considera gli oggetti uno per uno, e
misura quale frazione degli oggetti nominati non è presente nell'immagine. In
formula, $\mathrm{CHAIR}_i = \lvert\{\text{oggetti nominati e assenti}\}\rvert
/ \lvert\{\text{oggetti nominati}\}\rvert$, dove la $i$ sta per *instance*. Il
secondo considera le descrizioni, e misura quale frazione delle descrizioni
nomina almeno un oggetto assente: $\mathrm{CHAIR}_s = \lvert\{\text{descrizioni
con almeno un oggetto assente}\}\rvert / \lvert\{\text{descrizioni}\}\rvert$,
dove la $s$ sta per *sentence*. Si noti che «assente» vuol dire escluso
dall'elenco degli oggetti presenti nella fotografia, compilato a mano da chi ha
annotato le immagini (nel lavoro originale, le 80 categorie di COCO).

Supponiamo, ad esempio, che un modello scriva dieci descrizioni che nominano in
tutto quaranta oggetti, e che quattro di questi oggetti non ci siano,
distribuiti in tre descrizioni. Il primo rapporto vale allora
$4/40 = 0{,}10$, il secondo $3/10 = 0{,}30$. Di solito il secondo è il più
severo, perché basta una forchetta inventata per bocciare tutta la descrizione.
Non lo è sempre, però: una descrizione che inventa tre oggetti conta tre volte
nel primo rapporto e una volta sola nel secondo.

CHAIR funziona, ed è il capostipite delle misure che valutano ciò che il
modello scrive di sua iniziativa, invece di porgli domande. Il metodo ha però
quattro debolezze.

La prima è che vede soltanto gli oggetti dell'elenco: un colore sbagliato, un
conteggio sbagliato o una relazione spaziale rovesciata gli restano invisibili.
La seconda è che dipende dalla completezza delle annotazioni, per cui un oggetto
che nell'immagine c'è davvero, ma che nessuno ha annotato, viene contato come
allucinazione. La terza è che cercare parole in un testo libero è un metodo
approssimativo: funziona in media ma sbaglia sui casi atipici, perché si
confonde con le negazioni («non c'è nessuna forchetta» contiene la parola
«forchetta») e con i riferimenti generici.

La quarta è che il punteggio dipende da fattori estranei all'immagine, cioè
dalla formulazione della richiesta e dalla lunghezza della descrizione, perché
più si scrive, più si rischia di sbagliare. Gli autori di POPE
{cite}`li2023evaluating` hanno mostrato che due istruzioni di significato simile
possono raddoppiare i valori di CHAIR di uno stesso modello, e in qualche caso
invertire l'ordine fra due modelli. È questa l'obiezione che li ha portati a
seguire un'altra strada.

[Quando si vuole stabilire se un fenomeno esiste, una misura che varia per
ragioni estranee all'immagine è la peggiore che si possa usare]{.pt-matita},
perché il punteggio cambia insieme alla domanda mentre il modello resta
identico. Per questo conviene cambiare il tipo di domanda, più che cercare un
analizzatore del testo migliore.

## Una domanda con due sole risposte

L'impostazione che ha reso il problema trattabile è quella di POPE
{cite}`li2023evaluating`, dalle iniziali di *Polling-based Object Probing
Evaluation*, cioè una valutazione che sonda la presenza degli oggetti con una
serie di domande. Al modello non si chiede più una descrizione: gli si chiede
«c'è una forchetta in questa immagine?», e come risposta si accetta soltanto sì
o no. Il modello risponde con una parola sola, la risposta corretta si ricava
dall'elenco degli oggetti presenti, e nessun giudice deve interpretare niente.
L'alternativa sarebbe affidare la correzione a un secondo modello di linguaggio
(il modello giudice, l’*LLM-as-a-judge* di cui parlerà la {doc}`sezione su
LLMOps </MLOps/llmops>`); un secondo modello, però, ha i suoi difetti, e questi
entrano nella misura proprio dove si vuole misurare un difetto del primo.

La parte essenziale del metodo sta nel modo in cui si scelgono gli
oggetti assenti, più che nel formato binario. Chiedere «c'è una zebra?» davanti
a una cucina, da solo, misura poco: una domanda così serve come termine di
confronto per le altre.

`````{tab} Elementare

Chi prepara un esame lo rende facile o difficile scegliendo le domande. In
questo esame si risponde soltanto sì o no, e la difficoltà dipende tutta
dall'oggetto assente su cui si interroga. Ci sono tre modi di sceglierlo.

Nel primo prendi un oggetto a caso dall'elenco delle categorie. «C'è una
zebra?», davanti a un tavolo apparecchiato, è una domanda facilissima, perché
nessuna abitudine spinge verso il sì.

Nel secondo prendi gli oggetti che compaiono più spesso nelle fotografie in
generale. «C'è una persona?» è già una domanda più insidiosa, perché nelle
immagini raccolte dal web una persona c'è quasi sempre, e il modello lo ha
imparato.

Il terzo è il più difficile: prendi l'oggetto che di solito si trova *insieme*
a quelli presenti. Davanti al piatto e al coltello chiedi «c'è una forchetta?».
Qui l'abitudine spinge verso il sì con tutta la sua forza, ed è questa la
spinta che si vuole misurare.

Alla fine non si guarda un solo punteggio ma tre, e si osserva di quanto
scendono passando dalle domande facili a quelle difficili. [Quella discesa non
misura quanto il modello sia bravo: misura quanto si appoggi alle abitudini, e
a quali]{.pt-matita}.

`````

`````{tab} Superiore

Sia $\mathcal{O}$ l'insieme delle categorie annotate nel corpus e
$\mathcal{O}(\mathbf{I}) \subseteq \mathcal{O}$ il sottoinsieme di quelle
presenti nell'immagine $\mathbf{I}$. Le domande positive si estraggono da
$\mathcal{O}(\mathbf{I})$, le negative da
$\mathcal{O} \setminus \mathcal{O}(\mathbf{I})$, secondo tre distribuzioni:

$$
q_{\text{unif}}(o) \propto 1,
\qquad
q_{\text{freq}}(o) \propto \hat{p}(o),
\qquad
q_{\text{cooc}}(o) \propto \sum_{o' \in \mathcal{O}(\mathbf{I})} \hat{p}(o \mid o'),
$$

dove $\hat{p}(o)$ è la frequenza marginale della categoria $o$ nel corpus e
$\hat{p}(o \mid o')$ la sua frequenza condizionata alla presenza di $o'$. Nelle
ultime due condizioni non si campiona: si prendono i primi $k$ candidati in
ordine di punteggio, con $k$ pari al numero di domande negative assegnate
all'immagine. La prima condizione fa da controllo, mentre le altre due mettono
alla prova separatamente due priori diversi, quello marginale e quello
condizionato alla co-occorrenza. Di conseguenza [il divario fra le accuratezze
ottenute nelle tre condizioni stima quanto ciascun priore stia guidando la
risposta]{.pt-matita}.

Tre proprietà del disegno sperimentale ne fanno una misura in senso proprio, e
non un semplice sondaggio. In primo luogo l'insieme è bilanciato, con metà
delle domande a risposta sì e metà a risposta no, così che entrambe le
strategie degeneri (rispondere sempre sì, rispondere sempre no) ottengano
un'accuratezza pari al livello del caso. In secondo luogo la risposta è un
singolo token, e il confronto con la risposta corretta è quindi esatto e
riproducibile. Infine, accanto alle metriche si riporta la quota di sì,
$\hat{\rho} = \frac{1}{n}\sum_{i} \mathbb{1}[\hat{y}_i = \text{sì}]$, che è il
vero strumento diagnostico: un $\hat{\rho}$ lontano da $0{,}5$ indica che gli
errori cadono quasi tutti nello stesso verso, e che il modello segue una
tendenza propria più che rispondere alla domanda.

`````

Accanto ai punteggi delle tre condizioni serve sempre un altro numero, la
**quota di sì**, cioè la frazione delle domande a cui il modello ha risposto
«sì». La sua importanza si vede su un test bilanciato di tremila domande,
millecinquecento su oggetti presenti e millecinquecento su oggetti assenti, sul
quale si confrontano tre modelli: uno che risponde sempre sì, uno che guarda
l'immagine ma sbaglia spesso e uno che guarda e sbaglia poco.

```python
import numpy as np

# Un test bilanciato: 1500 domande su oggetti presenti, 1500 su oggetti assenti.
verita = np.array([1] * 1500 + [0] * 1500)      # 1 = l'oggetto c'e' davvero


def pagella(risposte):
    """(accuratezza, F1, quota di si') di un modello su questo test."""
    vp = ((risposte == 1) & (verita == 1)).sum()   # dice si', e c'e'
    fp = ((risposte == 1) & (verita == 0)).sum()   # dice si', e non c'e'
    fn = ((risposte == 0) & (verita == 1)).sum()   # dice no, e invece c'e'
    precision = vp / (vp + fp)
    recall = vp / (vp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    accuratezza = (risposte == verita).mean()
    return (round(float(accuratezza), 3), round(float(f1), 3),
            round(float((risposte == 1).mean()), 3))


def guarda_davvero(a):
    """Modello che risponde correttamente a una frazione a di ciascuna classe."""
    giuste = round(1500 * a)
    return np.concatenate([
        np.array([1] * giuste + [0] * (1500 - giuste)),      # sui presenti
        np.array([0] * giuste + [1] * (1500 - giuste)),      # sugli assenti
    ])


print("dice sempre si':      ", pagella(np.ones(3000, dtype=int)))
print("guarda, sbaglia molto:", pagella(guarda_davvero(0.60)))
print("guarda bene:          ", pagella(guarda_davvero(0.90)))
```

```text
dice sempre si':       (0.5, 0.667, 1.0)
guarda, sbaglia molto: (0.6, 0.6, 0.5)
guarda bene:           (0.9, 0.9, 0.5)
```

Il primo modello risponde sempre «sì» senza mai guardare, e sbaglia una domanda
su due: risponde correttamente a tutte le millecinquecento domande sugli
oggetti presenti e sbaglia tutte quelle sugli oggetti assenti. Lo stesso
comportamento compare in modelli reali: nella valutazione di POPE del 2023, con
gli oggetti assenti scelti a caso, LLaVA e MultiModal-GPT rispondevano «sì»
rispettivamente nel $95{,}4\%$ e nel $99{,}97\%$ dei casi, con un'accuratezza
di $0{,}54$ e di $0{,}50$ e una F1 di $0{,}687$ e di $0{,}667$
{cite}`li2023evaluating`.

Su un test bilanciato l'accuratezza mette il primo e il secondo modello
nell'ordine giusto ($0{,}5$ contro $0{,}6$). La F1, invece, che è il punteggio
con cui di solito si riassumono queste prove, premia il modello che dice sempre
sì, perché non tiene conto delle risposte «no» corrette.

È la stessa F1 delle {doc}`metriche di classificazione
</MachineLearning/metriche>`: combina due numeri, che per il primo modello sono
molto lontani fra loro. La recall è la frazione degli
oggetti presenti che il modello ha riconosciuto: chi risponde sempre «sì» non
se ne lascia sfuggire nemmeno uno, e ottiene quindi il valore massimo, $1$. La
precision è la frazione delle risposte «sì» che erano corrette, qui una su due,
cioè $0{,}5$. La F1 è la media armonica dei due numeri, cioè il doppio del loro
prodotto diviso la loro somma,
$2 \cdot 1 \cdot 0{,}5 / (1 + 0{,}5) = 0{,}667$. La media armonica è più vicina
al più piccolo dei due valori di quanto lo sia la media aritmetica, che qui
darebbe $0{,}75$.

Il secondo modello guarda l'immagine e sbaglia due volte su cinque, sia sulle
domande che richiedono un sì sia su quelle che richiedono un no. La sua F1 si
ferma a $0{,}60$, meno di quella del modello che risponde sempre sì.

Chi legge soltanto la F1, quindi, mette un modello che non ha usato un solo
pixel sopra uno che guarda davvero. La quota di sì
scioglie l'equivoco: vale $1{,}0$ per il primo e $0{,}5$ per il secondo, e
mostra che il primo non risponde alle domande, ma ripete sempre la stessa cosa.

Il protocollo ha tre limiti. Il primo è lo stesso di CHAIR: misura l'esistenza
degli oggetti e nient'altro, e colori, conteggi e relazioni restano fuori. Il
secondo è che la misura è pubblica, e la strategia per migliorarla è nota. Un
modello istruito a dire «no» più spesso può guadagnare punti senza vedere
meglio, e quando la sua quota di sì è tornata vicina a $0{,}5$ nemmeno questa
basta a smascherarlo. È un caso della legge di Goodhart, secondo cui una
misura, non appena diventa un obiettivo, smette di misurare ciò che misurava.

Il terzo limite è il più facile da dimenticare, perché non riguarda un difetto
di una delle due misure, ma il confine fra l'una e l'altra. Porre una domanda è
diverso dal chiedere una descrizione: POPE misura se il modello conferma la
presenza di un oggetto che non c'è, non se lo nomina di sua iniziativa mentre
scrive. Le due grandezze restano distinte, anche se gli autori di POPE, in una
prova su due modelli, trovano che gli oggetti negati compaiono di rado nelle
descrizioni, e che quelli nominati ricevono quasi sempre un «sì».

Un modello, infatti, può rispondere «no, non c'è nessuna forchetta» a chi glielo
chiede e continuare a nominarla quando descrive l'immagine, come nel tavolo
apparecchiato da cui siamo partiti. Per accorgersene serve ancora una misura sul
testo generato, con tutto il rumore che comporta, e per questo le due misure si
leggono insieme, senza che una sostituisca l'altra.

## Controllare la valutazione

Ci siamo chiesti se il modello abbia guardato l'immagine, e abbiamo risposto
con un protocollo di misura. La stessa domanda si può rivolgere alla
valutazione, perché anche una prova può essere superata senza guardare.

`````{tab} Elementare

Da mesi circola la fotocopia di un compito in classe, con le soluzioni. I voti
alti, a quel punto, non dicono più chi ha studiato, ma chi ha visto la
fotocopia. Per i modelli che vedono e parlano ci sono segni documentati che sia
successo qualcosa di simile. Le prove con cui si misurano questi sistemi sono
pubbliche e stanno sul web, lo stesso web su cui si addestrano:
domande e risposte finiscono quindi nel materiale di studio insieme a tutto il
resto.

C'è poi un secondo difetto, più banale e forse più grave: molte domande si
possono indovinare senza guardare la fotografia. A differenza delle domande a
cui si risponde sì o no, queste prove sono a crocette, e spesso la risposta si
ricava dalla domanda stessa, dalle alternative proposte («che animale c'è nella
foto? a) un cane, b) una sedia, c) un tavolo, d) una nuvola») o da ciò che
chiunque sa del mondo.

Per fortuna [un controllo molto semplice scopre entrambi i difetti: rifare
l'esame togliendo l'immagine]{.pt-matita}. I punti che il modello ottiene a
occhi chiusi non dipendono dalla fotografia.

Per sapere quale dei due difetti si ha davanti, si confronta quel voto con
quello di un compagno che ha letto gli stessi libri ma non ha mai seguito il
corso con le fotografie. Se il modello bendato supera quel compagno, la
fotocopia è arrivata anche a lui. Per questo un punteggio pubblicato andrebbe
sempre accompagnato dal voto a occhi chiusi.

`````

`````{tab} Superiore

Il fenomeno è stato quantificato nel 2024 dagli autori di MMStar
{cite}`chen2024mmstar`, ed è abbastanza ampio da rendere discutibili molti
punteggi pubblicati. I meccanismi sono due. Il primo è la **risolvibilità dal
solo testo**: uno dei modelli di solo linguaggio più forti, interrogato senza
alcuna immagine, supera la scelta casuale di oltre venti punti in media su sei
benchmark generalisti (GeminiPro, con due esempi nel prompt, ottiene $42{,}4$
di media contro $18{,}7$). La risposta, infatti, si ricava dalla domanda, dalle
opzioni o dalla conoscenza del mondo che il modello possiede già.

Il secondo meccanismo è la **fuga di dati** (*data leakage*): i test pubblici
finiscono nei corpora di addestramento. Sphinx-X-MoE
ottiene $43{,}6\%$ su MMMU senza immagini, cioè $17{,}9$ punti più del proprio
modello di linguaggio di base valutato senza esempi: è un indizio di
memorizzazione più che di deduzione. Con due esempi nel prompt, tuttavia, lo
scarto scende a $8{,}5$, e la stima della fuga dipende quindi dal protocollo.

Per questo gli autori propongono due misure, il **guadagno multimodale**
(*multi-modal gain*) e la **fuga multimodale** (*multi-modal leakage*),
definite da $\mathrm{MG} = S_{\text{img}} -
S_{\text{no}}$ e $\mathrm{ML} = \max(0,\, S_{\text{no}} - S_{\text{LLM}})$,
dove $S_{\text{img}}$ e $S_{\text{no}}$ sono i punteggi dello stesso sistema
con e senza immagini e $S_{\text{LLM}}$ quello del suo modello di linguaggio di
base. Il guadagno indica quanto si perde togliendo l'immagine. La fuga indica di
quanto il sistema completo, interrogato anche lui senza immagini, supera il
proprio modello di base; se lo supera, la differenza viene dai dati di
addestramento multimodali e non dall'aver guardato l'immagine.

Il rischio riguarda anche il protocollo di POPE, che si basa sulle annotazioni
di un corpus fotografico pubblico, COCO, presente nella miscela di
addestramento di quasi tutti i sistemi di cui si misura l'allucinazione. Qui
serve cautela: che il corpus faccia parte della miscela è noto; che questo
gonfi i punteggi è invece un rischio documentato su altri benchmark, e non una
misura pubblicata su questo protocollo. [In ogni caso il rimedio è uno solo:
rieseguire la prova e riportare il punteggio a immagine tolta accanto a quello
ordinario]{.pt-matita}. La stessa operazione, cioè il confronto fra la risposta
ottenuta con l'immagine e quella ottenuta senza, ricompare fra i rimedi in
decodifica, applicata alla generazione invece che alla valutazione.

`````

## Il difetto viene da più a monte

Finora il priore linguistico è comparso come un concorrente troppo forte
dell'immagine. Il meccanismo ha però una seconda componente, che agisce prima,
a monte del modello di linguaggio: a volte l'informazione che avrebbe permesso
di rispondere non gli arriva affatto.

`````{tab} Elementare

Due gemelli sono identici, tranne che per un piccolissimo neo sulla guancia di
uno dei due. Chi li guarda da lontano li vede uguali: il neo c'è, e da vicino si
vedrebbe, ma è così piccolo che chi guarda non ci fa caso, anche perché nessuno
gli ha mai detto che la differenza stava lì. Se poi gli chiedi «quale dei due è
Marco?», deve tirare a indovinare, e lo fa seguendo l'abitudine, perché non ha
nient'altro su cui basarsi.

Lo sguardo da lontano corrisponde all'encoder addestrato sulle didascalie del
web, quello descritto nella {doc}`sezione sull'allineamento di due spazi
</VisioneLinguaggio/allineare-due-spazi>`. Esistono coppie di fotografie che
una persona distingue a colpo d'occhio (un animale girato a destra e lo stesso
animale girato a sinistra, una scarpa allacciata e la stessa scarpa slacciata)
e che quell'encoder vede quasi identiche: la loro somiglianza supera $0{,}95$,
su una scala che arriva al massimo a $1$.

Un secondo osservatore, addestrato soltanto sulle immagini e senza aver mai
visto una didascalia, assegna alle stesse due foto una somiglianza inferiore a
$0{,}6$: per lui sono due cose diverse. La differenza, quindi, sta nelle
fotografie, ed è il primo osservatore a perderla. Chi ha imparato dalle
didascalie, infatti, conserva i tratti che queste nominano, e una didascalia
non dice quasi mai in quale verso è girato un animale. (Coppie del
genere non capitano per caso: i ricercatori le hanno cercate apposta, tenendo
solo quelle che il primo osservatore giudicava «quasi uguali» e il secondo
«diverse».)

Quando l'encoder distingue troppo poco, il modello di linguaggio colma la
lacuna con la risposta che di solito è vera, invece di rispondere «non lo so».
Per questo un punto cieco dell'encoder porta all'allucinazione, e non al
silenzio.

`````

`````{tab} Superiore

Il lavoro di Tong e colleghi {cite}`tong2024eyes`, del 2024, dà una definizione
operativa di **coppie cieche** (*CLIP-blind pairs*): due immagini
$\mathbf{I}_1, \mathbf{I}_2$ tali che

$$
\big\langle E_{\text{CLIP}}(\mathbf{I}_1), E_{\text{CLIP}}(\mathbf{I}_2) \big\rangle > 0{,}95
\qquad\text{e}\qquad
\big\langle E_{\text{SSL}}(\mathbf{I}_1), E_{\text{SSL}}(\mathbf{I}_2) \big\rangle < 0{,}6,
$$

dove $E_{\text{CLIP}}$ è la torre visiva di un modello contrastivo
{cite}`radford2021learning` ed $E_{\text{SSL}}$ un encoder auto-supervisionato
di sola visione; i vettori sono normalizzati, così che il prodotto scalare sia
un coseno. La seconda condizione indica che la differenza fra le due immagini
si può recuperare dai pixel, la prima che nell'embedding è quasi scomparsa. Da
queste coppie si ricavano domande a cui una persona risponde quasi sempre
correttamente, e gli errori dei modelli si raggruppano in nove famiglie
ricorrenti: orientamento e direzione, presenza di un dettaglio, stato e
condizione di un oggetto, quantità e conteggio, posizione e relazione spaziale,
colore e aspetto, caratteristiche fisiche e strutturali, testo scritto, punto
di vista e prospettiva.

Per spiegare perché la differenza non si recuperi a valle dell'encoder si
ricorre di solito a un argomento di teoria dell'informazione, che però non
basta. Il decoder vede soltanto $\mathbf{Z} =
E(\mathbf{I})$, quindi la catena $\mathbf{I} \to \mathbf{Z} \to Y$ è
markoviana, e per qualunque risposta $Y$ vale la disuguaglianza
dell'elaborazione dei dati (*data processing inequality*),
$\mathcal{I}(Y; \mathbf{I}) \le \mathcal{I}(\mathbf{Z}; \mathbf{I})$, dove
$\mathcal{I}$ è la mutua informazione. In altri termini, addestrare i
componenti che seguono l'encoder non aggiunge informazione sull'immagine.

L'argomento è corretto, ma in questo caso non vincola nulla. L'encoder è una
funzione deterministica, e le due immagini della coppia hanno coseno $0{,}95$,
cioè embedding *distinti*. Si noti che il coseno $0{,}95$ è misurato
sull'embedding globale dell'immagine, mentre un modello con connettore riceve
la griglia delle feature di patch del penultimo strato, che di solito
differiscono di più. Il legame fra le due cose è empirico: gli stessi modelli
sbagliano sulle domande costruite da quelle coppie.

Finché $E$ è iniettivo, $\mathcal{I}(\mathbf{Z}; \mathbf{I}) =
H(\mathbf{I})$, dove $H$ è l'entropia dell'immagine (finita, perché i pixel
sono già quantizzati), e un limite superiore pari a tutta l'informazione
disponibile non esclude nulla. La disuguaglianza diventerebbe un vincolo
effettivo se l'encoder mandasse le due immagini nello stesso punto, e il lavoro
citato non osserva questo fenomeno.

Il limite, quindi, riguarda il margine e non l'informazione. La differenza fra
le due immagini sopravvive nell'embedding, ma come un vettore di norma ridotta,
lungo una direzione che nulla, durante l'addestramento, ha mai chiesto al
decoder di leggere. Con vettori unitari e coseno $0{,}95$, la distanza fra i
due embedding è $\sqrt{2(1 - 0{,}95)} \approx 0{,}32$; e poiché la soglia è un
minimo, molte coppie sono ancora più vicine.

Se il decoder $g$ è lipschitziano di costante $L$, vale $\lVert
g(\mathbf{z}_1) - g(\mathbf{z}_2) \rVert \le L \lVert \mathbf{z}_1 -
\mathbf{z}_2 \rVert$: con $\mathbf{z}_1 \approx \mathbf{z}_2$ le due uscite
sono vincolate, in partenza, a somigliarsi, mentre le risposte corrette sono
opposte. Questa non è una dimostrazione di impossibilità, perché $L$ non viene
maggiorato, e per una rete profonda è molto grande. L'argomento indica
piuttosto che il decoder troverebbe quella distinzione solo cercandola, che
nulla nell'addestramento lo spinge a cercarla, e che il priore linguistico lo
porta a rompere il pareggio in un altro modo.

L'affermazione di teoria dell'informazione vale in senso forte solo in presenza
di rumore, che nei sistemi reali c'è (quantizzazione, precisione ridotta,
augmentation in addestramento): con il rumore $\mathcal{I}(\mathbf{Z};
\mathbf{I})$ diminuisce, e la disuguaglianza torna a vincolare. In ogni caso il
punto cieco a monte è il difetto, e l'allucinazione a valle è la sua
manifestazione.

`````

Lo stesso limite, visto dal lato del testo, compare nella {doc}`sezione
sull'allineamento di due spazi </VisioneLinguaggio/allineare-due-spazi>`. Il
gioco dell'abbinamento chiedeva soltanto di distinguere la didascalia vera da
quelle di altre fotografie prese a caso, e per vincerlo bastava riconoscere gli
oggetti. Ne derivava il comportamento a sacchetto di parole, che tratta la
frase come un insieme di parole senza ordine.

Dal lato dell'immagine vale la conseguenza speculare: [un tratto della
fotografia che non serve mai a fare quella scelta si può scartare senza perdere
niente]{.pt-matita}, perché l'addestramento non ha motivo di conservare un
tratto da cui la perdita non dipende. Ne sono esempi il verso in cui è girato
un animale, il numero degli oggetti o un particolare minuto: nessuno serve mai
a distinguere la didascalia vera da quelle di altre fotografie. Si tratta
dunque di un solo difetto, visto dai due lati.

Il rimedio a monte discende dalla diagnosi. Se un encoder addestrato sulle
didascalie perde ciò che le didascalie non nominano, gli si affianca un secondo
encoder addestrato sulle sole immagini, e si uniscono le rappresentazioni
prodotte dai due. Il modo in cui si uniscono cambia sia il risultato sia il
costo.

Una prima possibilità è mescolare i due vettori di ogni tessera con una somma
pesata, così che la sequenza mantenga la stessa lunghezza. Nelle prove di Tong
e colleghi questa fusione fa salire il punteggio sulle coppie cieche (da
$5{,}5$ a $18{,}7$, con un peso di tre parti su quattro per l'encoder di sola
visione), ma fa scendere la capacità di seguire le istruzioni da $81{,}8$ a
$75{,}8$.

In alternativa si mettono in fila i token dei due encoder, alternandoli e
rispettando l'ordine delle tessere. Questa soluzione conserva la capacità di
seguire le istruzioni e porta il punteggio a $16{,}7$, ma usa $512$ token
invece di $256$ {cite}`tong2024eyes`, con il costo di contesto calcolato nella
sezione {doc}`Il costo del dettaglio
</VisioneLinguaggio/risoluzione-e-dettaglio>`. In entrambi i casi, però,
bisogna far funzionare due encoder anziché uno, e il problema si sposta senza
scomparire.

## Rimedi, e nessuna cura

Le contromisure che il meccanismo del difetto suggerisce agiscono in tre punti
della catena: durante l'addestramento, nel momento in cui si scrive la risposta
e sulla risposta già scritta. Sull'addestramento si può intervenire in più
modi: ancorando la risposta alle coordinate, ripulendo i dati di istruzione
{cite}`yu2024hallucidoctor`, oppure ottimizzando le preferenze fra risposte con
e senza oggetti inventati. Per ciascun punto vediamo un solo rimedio; con il
secondo encoder, che interviene ancora più a monte, i punti diventano quattro.
La {numref}`fig-dove-nasce-ripara` li colloca sulla stessa catena lungo la
quale il difetto nasce.

```{figure} ../figures/dove-nasce-e-dove-si-ripara.svg
:name: fig-dove-nasce-ripara
:alt: Una catena di cinque riquadri in fila: dati di addestramento, encoder visivo, connettore, modello di linguaggio, risposta. Sopra la catena, in terracotta, i tre punti in cui il difetto nasce: nei dati di addestramento, perché le istruzioni le ha scritte un modello che l'immagine non l'ha vista; nell'encoder visivo, il punto cieco, perché quello che le didascalie non nominano non arriva; nel modello di linguaggio, il priore linguistico, perché quello che di solito si scrive batte un indizio debole. Sotto la catena, in teal, i quattro punti in cui si ripara: un secondo encoder addestrato sulle sole immagini, agganciato all'encoder; ancorare la risposta alle coordinate, agganciato all'addestramento; decodificare per differenza, agganciato al momento in cui la parola si sceglie; una seconda passata, agganciata alla risposta già scritta. In fondo: ogni rimedio agisce nel suo punto e non arriva a quello di un altro, perché quello che l'encoder ha perso la decodifica non lo fa tornare.
:width: 100%

La stessa catena letta due volte: sopra i tre punti in cui il difetto nasce,
sotto i quattro in cui si può intervenire. La lettura serve soprattutto a non
sbagliare rimedio, perché nessuna correzione delle probabilità delle parole può
recuperare una distinzione che l'encoder ha già perso.
```

**Ancorare la risposta a ciò che si vede.** Al modello non si chiede soltanto
*che cosa* c'è nell'immagine, ma anche *dove*: nella stessa risposta, accanto
al nome dell'oggetto, il modello scrive le quattro coordinate del riquadro che
lo contiene. I quattro numeri sono le coordinate di due angoli opposti del
rettangolo, quello in alto a sinistra e quello in basso a destra, espresse come
frazioni dell'immagine: zero su un bordo, uno sul bordo opposto.

I due lavori di riferimento seguono strade opposte. Kosmos-2
{cite}`peng2023kosmos` divide l'immagine in una griglia e assegna a ogni cella
un token nuovo, aggiunto al vocabolario del modello: un riquadro si scrive così
con due token, quello della cella dell'angolo in alto a sinistra e quello della
cella dell'angolo in basso a destra. Shikra {cite}`chen2023shikra`, invece,
scrive le coordinate come numeri decimali dentro la frase, come farebbe una
persona.

Per il problema dell'allucinazione la differenza fra le due strade conta poco.
Il priore linguistico suggerisce «una forchetta», ma non «una forchetta in
$0{,}42$, $0{,}31$, $0{,}55$, $0{,}60$», perché quei quattro numeri dal solo
testo si ricavano poco o niente. Al momento della risposta, l'affermazione
diventa così verificabile: chi legge può andare a guardare quel rettangolo.

Durante l'addestramento l'effetto è più profondo, e riguarda il gradiente, cioè
il segnale che corregge i pesi. Sbagliare le coordinate fa salire la perdita, e
per un oggetto piccolo che può trovarsi in punti molto diversi, come una
forchetta, indovinarle per abitudine funziona male: la perdita scende in modo
apprezzabile soltanto se il modello usa l'immagine. Per un oggetto grande e
quasi sempre nello stesso punto, come un tavolo, una parte delle coordinate si
indovina invece già dal priore.

**Decodificare per differenza.** Il secondo rimedio non modifica i pesi del
modello, ma il modo in cui si sceglie il token successivo.

`````{tab} Elementare

L'idea è fare al modello la stessa domanda due volte: la prima mentre guarda la
fotografia, la seconda mentre guarda la stessa fotografia rovinata di proposito,
coperta di disturbo finché non vi si distingue quasi più niente. Poi si tiene
soltanto la differenza fra le due risposte. Sono la lettura «a occhi aperti» e
quella «a occhi chiusi», anche se nel secondo caso gli occhi restano socchiusi:
l'immagine c'è ancora, ma è illeggibile. (C'è anche chi la toglie del tutto, ed
è una variante più drastica dello stesso rimedio.)

Se la parola «forchetta» risulta probabile in entrambi i casi, non viene dalla
foto ma dall'abitudine, e allora la si penalizza. Se «coltello» è probabile solo
a occhi aperti, la parola viene dalla foto, e la si premia. In pratica si parte
dal giudizio a occhi aperti e gli si toglie una dose della risposta che il
modello darebbe comunque; la grandezza della dose si regola con un numero
scelto in anticipo.

Serve però una precauzione, altrimenti il rimedio produce l'effetto opposto:
sottraendo senza limiti si premiano parole assurde, che a occhi chiusi erano
improbabilissime e a occhi aperti solo un po’ meno. Per questo, prima di
confrontare, la scelta si restringe alle parole che a occhi aperti hanno una
probabilità pari ad almeno un decimo di quella della parola più probabile:
dentro quel gruppo si confronta, fuori non si guarda nemmeno. Il calcolo,
infine, raddoppia, perché le letture sono due invece di una, e ogni parola
scritta richiede circa il doppio del tempo.

Restano due limiti. Se la sottrazione è troppo forte, sparisce anche la
forchetta dalle tavole in cui c'è, e si sostituisce un errore con un altro.
Inoltre, se l'encoder, guardando da lontano, non aveva distinto due cose,
chiedere due volte non le distingue: la differenza cambia l'ordine delle parole
in classifica, ma non aggiunge nemmeno un pixel.

`````

`````{tab} Superiore

La **decodifica contrastiva visiva** (*visual contrastive decoding*)
{cite}`leng2024mitigating` confronta la distribuzione del modello calcolata
sull'immagine originale con quella calcolata su un'immagine degradata.
Indichiamo con $\ell_\theta$ i logit del modello, con $\mathbf{x}$ il prompt
testuale, con $\mathbf{I}$ l'immagine e con $\mathbf{I}'$ la stessa immagine
degradata. Nel lavoro citato la degradazione è il rumore gaussiano del processo
diretto di diffusione, aggiunto finché la scena non è più riconoscibile;
varianti successive usano invece come termine di confronto l'assenza
dell'immagine. Il token successivo si sceglie secondo

$$
\ell_{\text{cd}}(y_t) = (1 + \alpha)\,\ell_\theta\big(y_t \mid y_{<t}, \mathbf{x}, \mathbf{I}\big)
- \alpha\,\ell_\theta\big(y_t \mid y_{<t}, \mathbf{x}, \mathbf{I}'\big),
$$

con la scelta ristretta all'insieme dei candidati plausibili

$$
\mathcal{V}_t = \Big\{ w \in V \;:\;
p_\theta\big(w \mid y_{<t}, \mathbf{x}, \mathbf{I}\big) \ge
\beta \max_{w' \in V} p_\theta\big(w' \mid y_{<t}, \mathbf{x}, \mathbf{I}\big) \Big\},
$$

dove $\alpha \ge 0$ regola la forza della correzione e $\beta \in (0,1)$ (in
pratica intorno a $0{,}1$) è la soglia di plausibilità, che impedisce alla
sottrazione di promuovere token del tutto improbabili. A meno delle costanti di
normalizzazione, la differenza dei due logit è il contributo visivo che compare
nella scomposizione della perdita. In altri termini, si decodifica sulla
log-probabilità calcolata con l'immagine intatta, corretta da $\alpha$ volte
una stima della mutua informazione puntuale,
$\ell_\theta(y_t \mid \cdot, \mathbf{I}) + \alpha\,\big[\ell_\theta(y_t \mid
\cdot, \mathbf{I}) - \ell_\theta(y_t \mid \cdot, \mathbf{I}')\big]$,
che nel limite $\alpha \to \infty$ si riduce alla sola mutua informazione
puntuale. L'approssimazione è la stessa della scomposizione della perdita, e
diventa ancora più grossolana quando $\mathbf{I}'$ è un'immagine degradata
anziché l'assenza dell'immagine.

Dalla stessa lettura seguono i limiti del metodo. Si tratta di un correttivo
applicato in decodifica, che non aggiunge informazione ma ridistribuisce quella
già presente, e che per ogni token richiede due passate in avanti, una con
l'immagine e una con l'immagine degradata, cioè circa il doppio del calcolo.

Nel lavoro originale (2024), con LLaVA-1.5 e le immagini di COCO, l'accuratezza
su POPE sale di circa quattro punti e mezzo con gli oggetti assenti scelti a
caso ($83{,}3 \to 87{,}7$), di tre punti e mezzo con quelli frequenti e di meno
di due con quelli che co-occorrono ($79{,}0 \to 80{,}9$). Il guadagno, quindi,
è minimo dove il priore è più forte.

Se la distinzione necessaria è già scomparsa in $E(\mathbf{I})$, il confronto
con $E(\mathbf{I}')$ non la fa ricomparire: la correzione sposta massa di
probabilità fra i token, ma non restituisce una dimensione che l'encoder ha
collassato. Con $\alpha$ grande, poi, si penalizza anche ciò che è al tempo
stesso vero e atteso, a cominciare dalla forchetta nelle foto in cui c'è, e si
sostituisce così un tipo di errore con l'altro.

`````

La {numref}`fig-decodifica-per-differenza` mostra il meccanismo su un piccolo
vocabolario di sei parole.

```{figure} ../figures/decodifica-per-differenza.svg
:name: fig-decodifica-per-differenza
:alt: Tre passi di decodifica, uno per parola. In alto la risposta cresce: un piatto, un coltello e un bicchiere. Sotto, per ogni passo, tre colonne di barre sullo stesso vocabolario di sei parole: le probabilità con la foto, quelle con la foto resa illeggibile e quelle che restano dopo aver sottratto i logaritmi delle seconde da quelli delle prime e aver rinormalizzato. Ai primi due passi la sottrazione conferma o premia la parola che l'immagine porta davvero; al terzo forchetta è la più alta in tutte e due le letture, quindi non viene dalla foto, e sottraendo sprofonda sotto bicchiere, che era seconda.
:width: 96%

Il rimedio seguito nel tempo: per ogni parola due letture, una sottrazione e
una scelta. Al terzo passo «forchetta» è in testa in tutte e due le letture, ed
è questo a escluderla, perché una parola che il modello direbbe comunque non
viene dall'immagine. In fondo al disegno compare la formula del rimedio: il
logaritmo della probabilità a occhi aperti, rafforzato, meno quello a occhi
chiusi. I numeri sono un esempio di prova: si sottrae per intero ciò che il
modello direbbe a occhi chiusi, e si considerano solo le parole che a occhi
aperti valgono almeno un decimo della prima (la «rosa» del disegno).
```

**Una seconda passata.** Il terzo rimedio prende la risposta già scritta, la
scompone in affermazioni elementari («c'è un piatto», «c'è una forchetta», «la
forchetta è a sinistra del piatto») e verifica ciascuna confrontandola con
l'immagine; le affermazioni che non superano la verifica si riscrivono o si
tolgono {cite}`yin2023woodpecker`. Per gli oggetti le domande di verifica sono
dello stesso tipo di quelle di POPE, estese al conteggio («c'è una forchetta?
quante?»), e a rispondere è un rilevatore di oggetti a vocabolario aperto. Si
tratta di un programma che trova e incornicia gli oggetti in una foto anche
quando la loro categoria non compariva nel suo elenco di addestramento. Per gli
attributi
le domande sono aperte («di che colore è?»), e il sistema le rivolge a un
modello addestrato a rispondere a domande sulle immagini. In questo modo il
protocollo di valutazione diventa un componente del sistema.

Nel lavoro citato (2023), su trecento domande POPE con gli oggetti assenti
scelti a caso, l'accuratezza di MiniGPT-4 passa dal 54,7% all’85,3%. Il costo
è un tempo di risposta (la latenza) più lungo, che cresce con il numero di
affermazioni da controllare.

Un secondo difetto è più insidioso: se a verificare è un modello della stessa
famiglia, questo ha lo stesso priore, e può confermare l'errore che doveva
scoprire. Il rimedio funziona nella misura in cui il secondo controllo
è indipendente dal primo, come lo sono un rilevatore di oggetti o una persona.

[Nessun rimedio elimina il fenomeno, che discende dal modo in cui si addestrano
i modelli]{.pt-matita}. Finché la funzione di perdita premia la continuazione
plausibile e l'immagine è soltanto uno dei dati da cui la risposta dipende, il
priore resta la via più breve verso una perdita bassa. I rimedi spostano il
punto di equilibrio: rendono le affermazioni controllabili, rendono meno
vantaggiosa la parola che il modello direbbe comunque e aggiungono un secondo
controllo indipendente. La domanda su quanto sia fragile un sistema messo nel
mondo tornerà nella sezione su {doc}`privacy e
robustezza </AIResponsabile/privacy-e-robustezza>`; qui la si pone a un sistema
che vede, e diventa meno teorica quando quel sistema comanda una mano.

## Dalla percezione all'azione

Un sistema capace di trasformare pixel e istruzioni in parole può trasformare
pixel e istruzioni in azioni, a una condizione: che le azioni si possano
scrivere come parole. Questo è possibile con la stessa procedura già usata per
i token d'immagine e per le coordinate dei riquadri, che divide una grandezza
continua in intervalli e dà un nome a ogni intervallo.

`````{tab} Elementare

Un braccio robotico riceve sette numeri: di quanto spostare la mano nelle tre
direzioni dello spazio, di quanto ruotarla attorno ai tre assi e quanto
stringere la pinza. Sono numeri continui, mentre un modello che scrive parole
sa soltanto scegliere una voce da un elenco. Per questo ciascun numero si
divide in 256 gradini, come le tacche di un righello, e a ogni gradino si dà un
nome preso in prestito dal vocabolario, scelto fra le parole che non si usano
quasi mai.

Da quel momento «sposta la mano di un centimetro in avanti» è una parola, e
produrre un movimento diventa la stessa operazione con cui si produce una frase:
scegliere sette parole una dopo l'altra. Si riusano i componenti di prima, cioè
l'encoder che guarda, il connettore che traduce e il modello che scrive; cambia
soltanto il contenuto dell'elenco finale. Mentre impara a muoversi, il modello
continua a leggere fotografie e frasi come faceva prima, e per questo può
eseguire un ordine che non ha mai visto in nessuna dimostrazione: nessuno,
guidando il robot, gli ha mai mostrato una banana, ma il modello sa che cosa
sia dalle fotografie e dalle frasi.

Il limite di questo metodo si vede sul righello. La lunghezza del righello si
stabilisce a partire dalle dimostrazioni raccolte, scartando a ciascun capo
l'uno per cento dei valori più lontani: un solo strattone registrato per
sbaglio allungherebbe il righello e allontanerebbe le tacche per tutti i
movimenti. Ad esempio, se la mano si può spostare al massimo di cinque
centimetri per volta, in avanti o all'indietro, il righello è lungo dieci
centimetri, e i 256 gradini lo dividono in tacche distanti meno di quattro
decimi di millimetro. Il braccio esegue sempre il gradino più vicino al comando
ricevuto, quindi sbaglia al massimo di mezzo gradino, cioè di due decimi di
millimetro: un errore che va benissimo per afferrare una tazza, ma molto meno
per infilare un ago.

`````

`````{tab} Superiore

Sia $\mathbf{a} \in \mathbb{R}^{7}$ l'azione (tre componenti di traslazione, tre
di rotazione e una per l'apertura della pinza), a cui si aggiunge un indicatore
binario di fine episodio. Ogni componente $j$ si discretizza in $B = 256$
intervalli uniformi fra $a_j^{\min}$ e $a_j^{\max}$, e l'indice dell'intervallo
diventa un token. Se il vocabolario contiene già un simbolo per ogni intero fino
a mille, si riusano quei simboli così come sono; altrimenti si sovrascrivono le
256 voci meno frequenti. La politica è allora

$$
\pi_\theta\big(\mathbf{a}, e \mid \mathbf{I}, \mathbf{x}\big) = \prod_{j=1}^{8}
p_\theta\big(k_j \mid k_{<j},\, E(\mathbf{I}),\, \mathbf{x}\big),
$$

dove $k_1$ è il token dell'indicatore $e$ di fine episodio (RT-2 lo mette per
primo, e l'ordine conta, perché ogni token è condizionato ai precedenti),
$k_2, \dots, k_8$ sono i token degli intervalli delle sette componenti,
$\mathbf{I}$ è l'osservazione e $\mathbf{x}$ l'istruzione in lingua naturale.
Si tratta della fattorizzazione autoregressiva descritta nella
{doc}`pagina sui grandi modelli linguistici
</Transformers/llm>`, applicata a una sequenza di lunghezza otto e con la
stessa cross-entropia come perdita.

Questa è l'impostazione di RT-2 {cite}`brohan2023rt2`, che addestra il modello
con un **co-fine-tuning** su una miscela di traiettorie robotiche e di dati
visione-linguaggio del web. Le traiettorie insegnano al modello a muoversi,
mentre il resto della miscela gli impedisce di dimenticare ciò che sapeva. Per
questo il modello può eseguire anche un'istruzione mai comparsa in nessuna
dimostrazione: il significato delle parole proviene da altri dati.

OpenVLA {cite}`kim2024openvla` riprende la discretizzazione di RT-2 in una
versione aperta e più piccola, con sette token per azione e senza indicatore di
fine, addestrata soltanto su traiettorie robotiche: 970 000 dimostrazioni, e
nessun dato del web nell'ottimizzazione (gli autori lasciano aperta la domanda
se aggiungerli sia utile). Il modello introduce poi due accorgimenti. Il primo
riguarda gli estremi $a_j^{\min}$ e $a_j^{\max}$, che non sono il minimo e il
massimo osservati, ma i quantili all’1% e al 99% delle azioni di addestramento,
perché un solo campione anomalo allargherebbe la scala e sprecherebbe gli
intervalli.

Il secondo riguarda l'encoder visivo, che concatena per canali le feature di un
modello contrastivo e quelle di un modello auto-supervisionato di sola visione.
È una scelta simile al rimedio dei due encoder affiancati, e gli autori la
motivano con il ragionamento spaziale; trovano inoltre che addestrare l'encoder
visivo con il fine-tuning, invece di congelarlo, sia cruciale per cogliere i
dettagli fini.

`````

La discretizzazione richiede poche righe di codice, che mostrano anche che cosa
esegue il braccio: quasi mai l'azione richiesta, ma il centro dell'intervallo
più vicino.

```python
import numpy as np

np.set_printoptions(precision=4, suppress=True)

# Sette gradi di liberta': 3 di traslazione (metri), 3 di rotazione (radianti),
# 1 per l'apertura della pinza. Gli estremi sono i quantili all'1% e al 99%
# delle dimostrazioni, non il minimo e il massimo.
basso = np.array([-0.05, -0.05, -0.05, -0.20, -0.20, -0.20, 0.0])
alto  = np.array([ 0.05,  0.05,  0.05,  0.20,  0.20,  0.20, 1.0])

N_BIN = 256           # i gradini del righello
PRIMO = 32000 - 256   # gli ultimi 256 identificativi di un vocabolario da 32.000


def in_token(a):
    """Da un'azione continua a sette identificativi di token."""
    frazione = (np.clip(a, basso, alto) - basso) / (alto - basso)   # in [0, 1]
    return PRIMO + np.minimum((frazione * N_BIN).astype(int), N_BIN - 1)


def in_azione(token):
    """E ritorno: il centro del gradino, l'unica cosa che il braccio esegue."""
    frazione = (token - PRIMO + 0.5) / N_BIN
    return basso + frazione * (alto - basso)


a = np.array([0.012, -0.004, 0.021, 0.05, -0.11, 0.0, 1.0])
print(in_token(a))                    # i sette identificativi
print(in_azione(in_token(a)))         # l'azione che il braccio esegue davvero
print((alto - basso) / (2 * N_BIN))   # mezzo gradino: l'errore massimo
```

```text
[31902 31861 31925 31904 31801 31872 31999]
[ 0.0119 -0.0041  0.0209  0.0508 -0.1102  0.0008  0.998 ]
[0.0002 0.0002 0.0002 0.0008 0.0008 0.0008 0.002 ]
```

L'errore massimo dell'arrotondamento è pari a mezzo intervallo: due decimi di
millimetro sulla traslazione e meno di un millesimo di radiante sulla
rotazione, cioè meno di un ventesimo di grado. L'errore di quantizzazione è
quindi piccolo e prevedibile. Gli altri tre difetti, invece, non si riducono a
un numero, e sono quelli che separano il video di una dimostrazione da un
impianto che lavora.

Il primo difetto è la frequenza dei comandi. Nel lavoro che nel 2023 ha
introdotto questo metodo {cite}`brohan2023rt2`, un modello da decine di
miliardi di parametri, eseguito su un gruppo di acceleratori remoti, emetteva
fra uno e tre comandi al secondo, e una versione ridotta a qualche miliardo di
parametri ne emetteva circa cinque; un controllore classico ne emette decine o
centinaia. Questa frequenza basta finché il compito è afferrare e spostare
oggetti, ma non basta per un movimento che deve reagire in fretta.

La dimensione del modello, però, non è l'unico fattore. OpenVLA, con sette
miliardi di parametri, produce circa sei comandi al secondo su una sola scheda
grafica, e lavori successivi hanno aumentato la frequenza a parità di modello.
Alcuni generano più azioni insieme, a blocchi, e nel 2025 sono arrivati a 26
volte la frequenza precedente {cite}`kim2025openvlaoft`. Altri cambiano il modo
di trasformare le azioni in token, perché la discretizzazione uniforme,
intervallo per intervallo e istante per istante, funziona male con i movimenti
fini ad alta frequenza {cite}`pertsch2025fast`. Altri ancora hanno abbandonato i
token di azione per un'uscita continua, generata con il {doc}`flow matching
</ModelliDiffusione/flow-matching>`, e inviano fino a cinquanta comandi al
secondo {cite}`black2024pi0`.

Il secondo difetto sta nel modo in cui il sistema sbaglia. Una parola
sbagliata si può rileggere, e nel caso peggiore qualcuno la prende per vera. Un
movimento sbagliato, invece, è già avvenuto: ha spostato un oggetto reale, e
magari lo ha rotto, e non esiste un pulsante «rigenera». In un impianto
industriale i tassi di guasto si contano in parti per milione, mentre i sistemi
di questa famiglia, sui compiti provati, hanno tassi di successo che nel
lavoro su OpenVLA (2024) restano di norma sotto il $90\%$, con una media del
$70{,}6\%$ sulle prove con BridgeData V2.

Il terzo riguarda i dati. Le traiettorie non si raccolgono dal web:
ognuna richiede un robot vero e una persona che lo guida, e la scala che si
raggiunge è lontanissima dai miliardi di token del testo. Anche la
generalizzazione, qui, cambia natura, perché cambiando robot cambia la relazione
fra il comando e il movimento, e la regola con cui il modello decide che cosa
fare (la sua politica) non si trasferisce come si trasferisce un prompt.

Il problema è vicino al *sim-to-real*, {doc}`lo scarto fra simulazione e mondo
fisico </DeepReinforcementLearning/controllo-continuo>`, ma ne è distinto: qui
la differenza è fra due robot veri, e nessuna quantità di didascalie può
colmarla. La scarsità dei dati spiega anche perché il
{doc}`capitolo sui world model </WorldModels/overview>`, cioè sui modelli che si
costruiscono una copia interna del mondo, riguarda da vicino un robot che
impara: fare prove in quella copia costa meno che farle sul robot vero.

Rispetto a un modello che vede e parla, il meccanismo aggiunge pochissimo,
perché [l'azione non richiede un'architettura propria: il sistema è quello di
tutto il capitolo, con un vocabolario un po’ più ampio]{.pt-matita}. Questo
spiega anche perché l'azione
e l'allucinazione sono legate: un sistema che allucina una forchetta scrive una
parola di troppo, mentre lo stesso sistema, quando comanda una mano, allucina
un movimento.

## Quattro scelte di progetto e un controllo

Sotto la pipa che aveva dipinto, Magritte scrisse che quella non era una pipa, e
chi guarda il quadro coglie subito la distanza fra il disegno, la cosa e la
parola. Per una macchina, cogliere quella distanza dipende dal punto in cui si
incontrano i due flussi, quello delle immagini e quello del testo.

Allineare due spazi senza fondere i flussi, cioè portare le foto e le frasi
nello stesso spazio di rappresentazione, produce un modello capace di cercare
ma non di parlare; e un allineamento fra due spazi non equivale a una
comprensione. Innestare un occhio su un modello che sa già parlare produce un
modello capace di conversare, e fra i modelli aperti si è diffuso il connettore
più semplice, quello che non comprime l'immagine, perché comprimere significa
scegliere che cosa tenere prima di conoscere la domanda. Fondere i due flussi
all'ingresso, in un unico vocabolario, produce un modello capace di generare
anche immagini, con due limiti: il pre-addestramento va rifatto o almeno
esteso, e l'arrotondamento al codebook perde parte dell'informazione. Il
dettaglio, infine, dipende dalla risoluzione, e ogni pixel in più si traduce in
spazio occupato nella sequenza.

A tutte e quattro le scelte si applica poi lo stesso controllo, che non è una
quinta tecnica ma un atteggiamento di diffidenza: [a ciascuna si chiede se i
due flussi si siano incontrati, o se il modello stia parlando di una fotografia
che non ha guardato]{.pt-matita}.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La forchetta che non c'era nasce dall'abitudine della lingua, che prevale
  sulla fotografia: è l'allucinazione visiva. Nelle didascalie una forchetta
  compare spesso accanto a un piatto e a un coltello, e un modello addestrato a
  scrivere frasi plausibili la scrive. Per l'addestramento, guardare l'immagine
  resta facoltativo.
- Un voto a sei righe di descrizione è una misura rumorosa, perché ogni parola
  va controllata. Funziona meglio chiedere «c'è una forchetta?», con risposta
  soltanto sì o no.
- Le domande difficili riguardano l'oggetto che di solito accompagna quelli
  presenti, mentre quelle su un oggetto preso a caso («c'è una zebra?») sono
  facili. Per questo si guardano tre punteggi, e la loro discesa misura
  l'abitudine, non la bravura.
- Il voto va letto insieme a quante volte il modello ha detto sì: chi dice
  sempre sì sbaglia una domanda su due, eppure ottiene, nel voto usato di
  solito, un punteggio migliore di chi guarda e sbaglia due volte su cinque.
  Alcuni modelli reali dicevano sì quasi sempre.
- Anche una prova può essere superata senza guardare: molte domande a
  crocette si indovinano dal testo, e le prove pubbliche finiscono nel
  materiale di studio dei modelli. Il controllo è rifare l'esame togliendo
  l'immagine.
- Una parte del problema nasce prima, nell'encoder che guarda: esistono coppie
  di fotografie che una persona distingue subito e l'encoder vede quasi
  uguali, come due gemelli visti da lontano. La differenza c'è ancora,
  come il neo, ma è così piccola che nessuno ha mai insegnato al modello a
  cercarla, e il modello, invece di dire «non lo so», ricorre all'abitudine.
- I rimedi a valle sono tre: farsi dire anche dov'è l'oggetto (l'abitudine
  non suggerisce le coordinate, o quasi), chiedere due volte e tenere la
  differenza fra occhi aperti e occhi chiusi, far ricontrollare la risposta da
  qualcuno di indipendente. A monte si aggiunge un secondo encoder che guarda
  da vicino. Nessuno elimina il problema: lo riducono soltanto.
- Gli stessi componenti comandano anche un braccio robotico: ogni comando si
  divide in 256 gradini, come le tacche di un righello, e ogni gradino diventa
  una parola, così muoversi diventa scrivere. Restano come limiti la distanza
  fra le tacche, i pochi comandi al secondo (che altri modi di generare le
  azioni stanno già moltiplicando), i dati che sul web non si trovano e il
  fatto che una mossa sbagliata è già avvenuta.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'allucinazione visiva non è soltanto un errore di percezione: la perdita si
  scompone in un priore linguistico più un contributo visivo, e dove la
  didascalia è già prevedibile dal testo il gradiente che spinge a usare
  l'immagine è debole. L'uso dell'immagine resta quindi facoltativo, e i dati
  di istruzione generati possono già contenere oggetti inventati.
- Le due misure sono costrutti diversi, e non due letture della stessa
  grandezza. CHAIR {cite}`rohrbach2018object` conta gli oggetti allucinati in
  una descrizione libera (è una misura generativa, rumorosa, sensibile
  all'istruzione e alla lunghezza); POPE {cite}`li2023evaluating` misura che
  cosa il modello conferma su domande binarie, con gli oggetti assenti scelti a
  caso, per frequenza o per co-occorrenza, e il divario fra le tre condizioni
  misura il priore, non la bravura. Le due misure si leggono insieme.
- Il test deve essere bilanciato e va letto insieme alla quota di sì. Un
  modello che risponde sempre «sì» non guarda mai, eppure ottiene una F1 di
  $0{,}667$, superiore a quella di un modello che guarda e sbaglia due volte su
  cinque ($0{,}60$); l'accuratezza, invece, li ordina nel modo giusto. Nel
  protocollo originale, con gli oggetti assenti scelti a caso, LLaVA rispondeva
  sì nel $95{,}4\%$ dei casi e MultiModal-GPT nel $99{,}97\%$.
- Anche un benchmark può essere superato senza guardare: molte domande sono
  risolvibili dal solo testo, e i test pubblici finiscono nei corpora di
  addestramento {cite}`chen2024mmstar`, anche se la stima della fuga dipende
  dal protocollo. Il controllo più semplice consiste nel rieseguire la prova a
  immagine tolta e nel riportare il divario.
- Una parte del difetto sta a monte: esistono coppie di immagini con embedding
  contrastivi quasi identici (coseno oltre $0{,}95$) che un encoder di sola
  visione separa nettamente {cite}`tong2024eyes`. La differenza sopravvive, ma
  con un margine così sottile che nulla, durante l'addestramento, ha insegnato
  al decoder a leggerlo, e il modello rompe il pareggio ricorrendo al priore.
  È il limite composizionale descritto nella sezione sull'allineamento di due
  spazi {cite}`radford2021learning`, visto dal lato dell'immagine.
- I rimedi a valle sono tre: ancorare la risposta alle coordinate (che il
  priore indovina poco, tranne per gli oggetti grandi e fissi), decodificare
  per differenza fra la distribuzione con l'immagine e quella con l'immagine
  degradata (con una soglia di plausibilità che limita la sottrazione, e con
  guadagni minimi dove il priore è più forte), e una seconda passata di
  verifica (utile solo se indipendente). A monte si aggiunge un secondo encoder
  di sola visione, con un costo in token o in capacità di seguire le
  istruzioni. Questi rimedi riducono il fenomeno, ma non lo eliminano.
- Discretizzando i comandi di un robot in 256 intervalli per grado di libertà,
  l'azione diventa una sequenza di token {cite}`brohan2023rt2`,
  {cite}`kim2024openvla`, e si riusa per intero l'architettura dei modelli che
  vedono e parlano. Restano come limiti il passo di quantizzazione, la
  frequenza di controllo (pochi hertz nei primi modelli, molti di più generando
  le azioni a blocchi o in forma continua), i dati che non si raccolgono dal
  web e un modello di errore in cui il movimento sbagliato è già avvenuto.
```

`````

L'azione si può dunque scrivere come una sequenza di parole, e un modello che
scrive azioni sbaglia come uno che scrive parole, con sicurezza e senza
accorgersene. A un modello che comanda un braccio manca però il resto del
lavoro: scomporre un compito lungo in passi, ricordare che cosa ha già provato
e controllare l'esito di ogni passo. Sono compiti che spettano a un sistema
costruito attorno al modello, ed è da qui che comincia il {doc}`capitolo sugli
agenti </Agenti/overview>`.
